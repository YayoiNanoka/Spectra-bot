"""Regression tests for PR #127: literal newlines, reminders, and meme hints."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.bot import SpectraBot, UnmuteAnchor, _format_unmute_reminder
from spectra.config import AppConfig, LLMConfig, ProactiveConfig, ProactivePromptsConfig
from spectra.db import Database
from spectra.kb import KBEntity, format_kb_for_speaker
from spectra.llm import AgentResult, LLMClient, TokenUsage
from spectra.memory import (
    JargonEntry,
    format_jargon_reminder,
    format_mid_episode_user_reminder,
)
from spectra.messages import MessageStore
from spectra.napcat import NapCatAdapter, sanitize_outbound_reply_text
from spectra.personas import PersonaStore
from spectra.proactive import ProactiveChatScheduler
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT, PromptLoader
from spectra.reply_refs import (
    ReplyReference,
    ReplyRefHit,
    format_reply_refs_reminder,
    render_variant,
)
from spectra.sanitizer import (
    clean_assistant_text,
    is_dirty_assistant_text,
    normalize_literal_newlines,
)
from spectra.sessions import (
    SessionStore,
    _strip_outer_reminder_tag,
    format_datetime_reminder,
)
from spectra.stickers import extract_sticker_queries


class _TraceWaiter:
    def __init__(self, bot: SpectraBot) -> None:
        assert bot.trace_logger is not None
        self._real_write = bot.trace_logger.write
        self._count = 0
        self._changed = asyncio.Event()
        bot.trace_logger.write = self._wrapped_write  # type: ignore[method-assign]

    async def _wrapped_write(self, entry: Any) -> None:
        await self._real_write(entry)
        self._count += 1
        self._changed.set()

    async def wait_count(self, expected: int, *, max_wait_sec: float = 2.0) -> None:
        async with asyncio.timeout(max_wait_sec):
            while self._count < expected:
                self._changed.clear()
                await self._changed.wait()


class _FakeProactiveLLM:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.calls: list[dict[str, Any]] = []

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        effort: str = "default",
        session_key: str | None = None,
        scene: str | None = None,
    ) -> AgentResult:
        self.calls.append({"messages": list(messages), "session_key": session_key})
        return AgentResult(
            content=self._reply,
            steps=1,
            usage=TokenUsage(input_other=10, input_cached=0, output=8),
            messages=list(messages),
        )


# ---------------------------------------------------------------------------
# 1. normalize_literal_newlines boundaries & JSON isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("普通消息无转义", "普通消息无转义"),
        ("DESU～\\n就群里随便聊聊", "DESU～\n就群里随便聊聊"),
        ("DESU\\n就群里随便聊聊", "DESU\n就群里随便聊聊"),
        ("哈哈\\nhello", "哈哈\nhello"),
        ("hello \\nworld", "hello \nworld"),
        ("嘛\\n&&委屈&&", "嘛\n&&委屈&&"),
        ("ok\\n&&委屈&&", "ok\n&&委屈&&"),
        ("好的\\n", "好的\n"),
        ("第一句\\r\\n第二句", "第一句\n第二句"),
        ("foo\\r\\nbar", "foo\nbar"),
        ("foo\\n\\nbar", "foo\n\nbar"),
        # Escaped double-backslash + n stays untouched
        ("字面量 \\\\n 不应被展开", "字面量 \\\\n 不应被展开"),
        ("a\\\\nb", "a\\\\nb"),
        # Windows paths & ASCII identifiers stay untouched
        ("路径在 C:\\new\\notes.txt", "路径在 C:\\new\\notes.txt"),
        ("标识符 foo\\name 不应拆行", "标识符 foo\\name 不应拆行"),
        ("C:\\new\\n第二句", "C:\\new\n第二句"),
        # Inline code & fenced code blocks stay untouched
        ("用 `a\\nb` 表示换行\\n下一句", "用 `a\\nb` 表示换行\n下一句"),
        (
            "代码示例\\n```python\nprint('a\\nb')\n```\\n收尾",
            "代码示例\n```python\nprint('a\\nb')\n```\n收尾",
        ),
    ],
)
def test_normalize_literal_newlines_boundaries(raw: str, expected: str) -> None:
    assert normalize_literal_newlines(raw) == expected


def test_clean_assistant_text_never_corrupts_json_escaped_newlines() -> None:
    json_payload = '{"summary": "第一行\\n第二行", "notes": "C:\\\\new\\\\path"}'
    cleaned = clean_assistant_text(json_payload)
    assert cleaned == json_payload
    parsed = json.loads(cleaned)
    assert parsed["summary"] == "第一行\n第二行"
    assert parsed["notes"] == "C:\\new\\path"


def test_normalize_before_sticker_extraction_splits_sticker_cleanly() -> None:
    raw = "嘛\\n&&委屈&&"
    normalized = normalize_literal_newlines(clean_assistant_text(raw))
    reply_text, queries = extract_sticker_queries(normalized, max_queries=2)
    reply_text = sanitize_outbound_reply_text(reply_text, has_stickers=bool(queries))
    assert reply_text == "嘛"
    assert queries == ["委屈"]
    assert "\\n" not in reply_text


async def test_bot_chat_exit_normalizes_literal_newlines_before_sticker_extract(
    tmp_path: Path,
) -> None:
    """End-to-end: chat reply converts literal \\n before sticker extraction."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    (prompts_dir / "default.md").write_text("测试人设", encoding="utf-8")

    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        llm=LLMConfig(
            base_url="http://mock.local/v1",
            api_key="sk-test",
            model="test-model",
        ),
        session={
            "prompts_dir": prompts_dir,
            "timezone": "Asia/Shanghai",
            "datetime_system_prompt": True,
        },
        napcat={"segmented_reply": {"enable": False}},
        access={"owner_qq": "10001"},
        vision={"enabled": False},
        memory={"enabled": False},
        kb={"enabled": False},
        stickers={
            "enabled": True,
            "storage_dir": tmp_path / "stickers",
            "max_stickers_per_turn": 1,
            "send_probability": 0.0,
        },
        trace={"enabled": True, "path": tmp_path / "trace.jsonl"},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-pr127",
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "嘛\\n&&委屈&&",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6},
            },
        )

    llm_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk_client = AsyncOpenAI(
        api_key="sk-test",
        base_url=cfg.llm.base_url,
        http_client=llm_http,
        max_retries=0,
    )
    llm_client = LLMClient(cfg.llm, openai_client=sdk_client, retry_wait=wait_none())

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {"message_id": 500 + len(rpc_calls)}

    bot = SpectraBot(cfg, llm_client=llm_client)
    try:
        async with bot:
            assert bot.adapter is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 20002,
                    "message_id": 901,
                    "time": 1700000100,
                    "sender": {"nickname": "小明"},
                    "message": [{"type": "text", "data": {"text": "怎么啦"}}],
                }
            )
            await waiter.wait_count(1)
            assert rpc_calls[0][0] == "send_private_msg"
            assert rpc_calls[0][1]["message"] == [
                {"type": "text", "data": {"text": "嘛"}}
            ]
    finally:
        await sdk_client.close()
        await llm_http.aclose()


# ---------------------------------------------------------------------------
# 2. Sanitizer strips both <system_reminder> and <system-reminder>
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dirty", "expected"),
    [
        ("<system-reminder>内部提示</system-reminder>你好", "你好"),
        ("<SYSTEM-REMINDER>大写提示\n多行</SYSTEM-REMINDER>正文", "正文"),
        ("前半段<system-reminder>未闭合残留", "前半段"),
        ("前半段</system-reminder>", "前半段"),
        ("<system_reminder>下划线提示</system_reminder>你好", "你好"),
        ("前半段<system_reminder>下划线未闭合", "前半段"),
        ("前半段</system_reminder>", "前半段"),
    ],
)
def test_sanitizer_strips_both_reminder_tag_variants(dirty: str, expected: str) -> None:
    assert is_dirty_assistant_text(dirty) is True
    assert clean_assistant_text(dirty) == expected


# ---------------------------------------------------------------------------
# 3. Unified <system-reminder> write side & dual-compatible read side
# ---------------------------------------------------------------------------


def test_all_reminder_writers_emit_hyphen_tag_and_readers_accept_both() -> None:
    dt_rem = format_datetime_reminder(
        1_700_000_000, ZoneInfo("Asia/Shanghai"), "Asia/Shanghai"
    )
    assert dt_rem.startswith("<system-reminder>\n")
    assert dt_rem.endswith("\n</system-reminder>")
    assert "<system_reminder>" not in dt_rem

    unmute_rem = _format_unmute_reminder(
        UnmuteAnchor(
            group_id="100",
            unmuted_at=1_700_000_000,
            expires_at=1_700_000_600,
            operator_name="群主",
            duration_sec=60,
        )
    )
    assert unmute_rem.startswith("<system-reminder>\n")
    assert unmute_rem.endswith("\n</system-reminder>")

    jargon_rem = format_jargon_reminder(
        [JargonEntry(1, "100", "坐牢", "卡关", 0.9, 1, 100)]
    )
    assert jargon_rem.startswith("<system-reminder>\n")
    assert jargon_rem.endswith("\n</system-reminder>")

    newcomer_rem = format_mid_episode_user_reminder([("小明", "早起打工人")])
    assert newcomer_rem.startswith("<system-reminder>\n")
    assert newcomer_rem.endswith("\n</system-reminder>")

    kb_rem = format_kb_for_speaker(
        [
            KBEntity(
                id=1,
                scope="global",
                name="测试词条",
                card="测试说明",
                basis="explicit",
                sources=(),
                embedding=None,
                embedding_model=None,
                verified_at=None,
                updated_at=100,
                aliases=(),
            )
        ]
    )
    assert kb_rem.startswith("<system-reminder>\n")
    assert kb_rem.endswith("\n</system-reminder>")

    # Read side accepts both underscore and hyphen outer tags.
    assert (
        _strip_outer_reminder_tag("<system_reminder>\n内容A\n</system_reminder>")
        == "内容A"
    )
    assert (
        _strip_outer_reminder_tag("<system-reminder>\n内容B\n</system-reminder>")
        == "内容B"
    )


async def test_proactive_prompt_wrapping_accepts_both_tags_and_normalizes_newlines(
    tmp_path: Path,
) -> None:
    """Proactive scheduler wraps prompts in <system-reminder> and normalizes \\n."""
    tz = ZoneInfo("Asia/Shanghai")
    t0 = int(datetime(2026, 6, 15, 10, 0, tzinfo=tz).timestamp())
    t1 = t0 + 35 * 60

    async def _run_case(custom_prompt: str, sub: str) -> tuple[str, list[str]]:
        prompts_dir = tmp_path / f"prompts_{sub}"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        cfg = AppConfig(
            db={"path": tmp_path / f"{sub}.db"},
            access={"owner_qq": "10001"},
            napcat={"segmented_reply": {"enable": False}},
            vision={"enabled": False},
            memory={"enabled": False},
            stickers={"enabled": False},
            session={"prompts_dir": prompts_dir, "timezone": "Asia/Shanghai"},
            trace={"enabled": False},
            proactive=ProactiveConfig(
                enabled=True,
                include_owner=True,
                target_users=[],
                quiet_hours_start=0,
                quiet_hours_end=8,
                min_interval_minutes=20,
                max_interval_minutes=20,
                idle_before_trigger_minutes=30,
                max_unanswered=3,
                prompts=ProactivePromptsConfig(proactive_turn_prompt=custom_prompt),
            ),
        )
        db = Database(cfg.db.path)
        await db.connect()
        try:
            msg_store = MessageStore(db)
            await msg_store.init()
            session_store = SessionStore(db, msg_store, cfg.session)
            await session_store.init()
            persona_store = PersonaStore(db, prompts_dir=prompts_dir)
            await persona_store.init()
            adapter = NapCatAdapter(cfg, msg_store)
            sent_texts: list[str] = []

            async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
                if action == "send_private_msg":
                    text = "".join(
                        seg["data"]["text"]
                        for seg in params.get("message", [])
                        if seg.get("type") == "text"
                    )
                    sent_texts.append(text)
                return {"message_id": 300 + len(sent_texts)}

            adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            llm = _FakeProactiveLLM("哈喽\\n在忙啥呀")
            sched = ProactiveChatScheduler(
                db,
                cfg,
                message_store=msg_store,
                session_store=session_store,
                persona_store=persona_store,
                llm_client=llm,  # type: ignore[arg-type]
                adapter=adapter,
                rand_fn=lambda: 0.0,
            )
            await sched.init()
            await sched.record_user_activity("10001", now_ts=t0)
            assert await sched.run_once(now_ts=t1) == ["10001"]
            assert len(llm.calls) == 1
            return str(llm.calls[0]["messages"][-1]["content"]), sent_texts
        finally:
            await db.close()

    plain_out, plain_sent = await _run_case("普通主动提醒 {now_str}", "plain")
    assert plain_out.startswith("<system-reminder>\n普通主动提醒 ")
    assert plain_out.endswith("\n</system-reminder>")
    assert plain_sent == ["哈喽\n在忙啥呀"]

    legacy_out, _ = await _run_case(
        "<system_reminder>\n自定义旧标签 {now_str}\n</system_reminder>", "legacy"
    )
    assert legacy_out.startswith("<system_reminder>\n自定义旧标签 ")
    assert "<system-reminder>" not in legacy_out

    hyphen_out, _ = await _run_case(
        "<system-reminder>\n自定义新标签 {now_str}\n</system-reminder>", "hyphen"
    )
    assert hyphen_out.count("<system-reminder>") == 1


# ---------------------------------------------------------------------------
# 4. Prompt files contain no literal \n teaching & stay synchronized
# ---------------------------------------------------------------------------


def test_speaker_system_prompt_has_no_literal_backslash_n_and_is_synced() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    md_text = (repo_root / "prompts" / "speaker_system.md").read_text(encoding="utf-8")
    assert "\\n" not in md_text
    assert "想分几条发就直接换行，一行就是一个气泡" in md_text
    assert "\\n" not in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "想分几条发就直接换行，一行就是一个气泡" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert md_text.strip() == DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()

    loader = PromptLoader(repo_root / "prompts")
    status = loader.get_speaker_system_prompt_status()
    assert status["is_custom"] is False


# ---------------------------------------------------------------------------
# 5. Reply refs prefer hint discourages redundant self-intro / explanation
# ---------------------------------------------------------------------------


def test_reply_refs_prefer_reminder_includes_concise_meme_hint() -> None:
    ref = ReplyReference(
        id=1,
        title="你是谁",
        situation="被问到你是谁时玩梗回复",
        keywords=("你是谁",),
        variants=("我是{bot_name}，{user_name}的专属猫娘！",),
        mode="prefer",
    )
    rendered = render_variant(
        ref.variants[0],
        bot_name="小蓝",
        user_name="阿明",
        owner_name="阿明",
    )
    assert rendered == "我是小蓝，阿明的专属猫娘！"
    hit = ReplyRefHit(
        ref=ref,
        match_source="keyword",
        score=1.0,
        rendered_variants=(rendered,),
    )
    reminder = format_reply_refs_reminder([hit], wrap_tag=True)
    assert reminder.startswith("<system-reminder>\n")
    assert reminder.endswith("\n</system-reminder>")
    assert "用梗就直接用，梗就是完整回复，别再补解释或自我介绍" in reminder


# ---------------------------------------------------------------------------
# 6. WebUI Model Call Inspector reminder badge contract
# ---------------------------------------------------------------------------


def test_webui_reminder_badge_ignores_datetime_only_blocks() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    js_src = (repo_root / "spectra" / "static" / "webui.js").read_text(encoding="utf-8")
    m = re.search(
        r"const hasNonDatetimeReminder = \(text\) => \{[\s\S]*?\n    \};",
        js_src,
    )
    assert m is not None, "hasNonDatetimeReminder helper missing in webui.js"

    cases = [
        ("", False),
        ("普通历史消息", False),
        (
            "哈喽\n<system-reminder>\n"
            "Current datetime: 2026-04-01 12:00 (CST), Weekday: Wednesday\n"
            "</system-reminder>",
            False,
        ),
        (
            "哈喽\n<system_reminder>\n"
            "Current datetime: 2026-04-01 12:00 (CST), Weekday: Wednesday\n"
            "</system_reminder>",
            False,
        ),
        (
            "哈喽\n<system-reminder>\n"
            "Current datetime: 2026-04-01 12:00 (CST), Weekday: Wednesday\n"
            "</system-reminder>\n\n<system-reminder>\n"
            "【优先回复 / 玩梗参考】\n- 「测试」：梗\n</system-reminder>",
            True,
        ),
        (
            "<system-reminder>\n【当前发言人】小明\n</system-reminder>",
            True,
        ),
        (
            "<system_reminder>\n【群状态提示】刚刚解禁\n</system_reminder>",
            True,
        ),
    ]
    node_script = (
        m.group(0)
        + "\nconst cases = "
        + json.dumps(cases, ensure_ascii=False)
        + ";\n"
        + """
for (const [text, expected] of cases) {
  const actual = hasNonDatetimeReminder(text);
  if (actual !== expected) {
    console.error("Mismatch:", { text, expected, actual });
    process.exit(1);
  }
}
"""
    )
    proc = subprocess.run(
        ["node", "-e", node_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
