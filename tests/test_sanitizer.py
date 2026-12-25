"""Unit and integration tests for spectra.sanitizer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from spectra.config import LLMConfig, SessionConfig
from spectra.db import Database
from spectra.llm import LLMClient, ToolSpec
from spectra.messages import MessageStore
from spectra.sanitizer import clean_assistant_text, is_dirty_assistant_text
from spectra.sessions import SessionStore


def test_clean_and_detect_system_reminder_and_dsml_and_tool_tags() -> None:
    clean_text = "普通中文回复\n\n第二段内容。"
    assert is_dirty_assistant_text(clean_text) is False
    assert clean_assistant_text(clean_text) == clean_text
    assert is_dirty_assistant_text("") is False
    assert clean_assistant_text("") == ""

    cases = [
        (
            "你好 <system_reminder>内部时间提示\n多行</system_reminder> 世界",
            "你好  世界",
        ),
        (
            "正文\n<system_reminder>未闭合提示",
            "正文",
        ),
        (
            "正文</system_reminder>",
            "正文",
        ),
        (
            "你好 <system-reminder>连字符内部提示\n多行</system-reminder> 世界",
            "你好  世界",
        ),
        (
            "正文\n<system-reminder>连字符未闭合提示",
            "正文",
        ),
        (
            "正文</system-reminder>",
            "正文",
        ),
        (
            '好的\n<｜DSML｜function_calls><｜DSML｜invoke name="x"/>'
            "</｜DSML｜function_calls>\n完事",
            "好的\n\n完事",
        ),
        (
            '前文<|DSML|parameter name="a">后文',
            "前文后文",
        ),
        (
            "嗯<｜tool▁calls▁begin｜>call body<｜tool▁calls▁end｜>好",
            "嗯好",
        ),
        (
            "测试<｜tool▁sep｜>内容",
            "测试内容",
        ),
        (
            '查一下<tool_call>{"name":"search"}</tool_call>结果',
            "查一下结果",
        ),
        (
            "User ID: 123456, Nickname: Alice\n你好呀",
            "你好呀",
        ),
        (
            "[Alice(123456) 14:05]: 第一行\n[Spectra]: 第二行",
            "第一行\n第二行",
        ),
    ]
    for dirty, expected in cases:
        assert is_dirty_assistant_text(dirty) is True, dirty
        assert clean_assistant_text(dirty) == expected


def test_clean_collapses_trailing_spaces_and_extra_blank_lines() -> None:
    raw = "第一行   \n\n\n\n第二行  \n"
    assert clean_assistant_text(raw) == "第一行\n\n第二行"


async def test_sanitizer_wired_in_message_store_and_session_context() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(
            db, msg_store, SessionConfig(datetime_system_prompt=False)
        )
        await session_store.init()

        # 1. MessageStore.append_message cleans assistant rows, leaves user rows intact.
        await msg_store.append_message(
            group_id="100",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="嗨",
            created_at=1700000001,
        )
        await msg_store.append_message(
            group_id="100",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="[Spectra]: 哈喽<system_reminder>leak</system_reminder>",
            created_at=1700000002,
        )
        rows = await msg_store.get_group_messages("100")
        assert rows[1].content == "哈喽"

        # 2. Insert legacy dirty assistant rows directly into DB.
        await db.execute(
            "INSERT INTO messages "
            "(group_id, user_id, sender_name, role, content, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "100",
                "99999",
                "Spectra",
                "assistant",
                "<system_reminder>only-dirty</system_reminder>",
                1700000003,
            ),
        )
        await msg_store.append_message(
            group_id="100",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="继续",
            created_at=1700000004,
        )
        await db.execute(
            "INSERT INTO messages "
            "(group_id, user_id, sender_name, role, content, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "100",
                "99999",
                "Spectra",
                "assistant",
                "[Spectra]: 干净回复<tool_call>bad</tool_call>",
                1700000005,
            ),
        )

        ctx = await session_store.build_context(
            session_key="group:100",
            group_id="100",
            user_id="10001",
            system_prompt="sys",
        )
        assistant_msgs = [m["content"] for m in ctx if m["role"] == "assistant"]
        assert assistant_msgs == ["哈喽", "干净回复"]
    finally:
        await db.close()


async def test_sanitizer_wired_in_llm_preserves_tool_calls() -> None:
    calls: list[dict[str, Any]] = []
    step_idx = 0

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal step_idx
            calls.append(kwargs)
            step_idx += 1
            if step_idx == 1:
                tc = SimpleNamespace(
                    id="call_1",
                    type="function",
                    function=SimpleNamespace(name="ping", arguments="{}"),
                )
                return SimpleNamespace(
                    model="gpt-4o",
                    choices=[
                        SimpleNamespace(
                            finish_reason="tool_calls",
                            message=SimpleNamespace(
                                content="<system_reminder>leak</system_reminder>",
                                tool_calls=[tc],
                            ),
                        )
                    ],
                    usage=None,
                )
            return SimpleNamespace(
                model="gpt-4o",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="[Spectra]: 最终答案<｜DSML｜function_calls>bad",
                            tool_calls=None,
                        ),
                    )
                ],
                usage=None,
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    client = LLMClient(
        LLMConfig(api_key="sk-test", model="gpt-4o"),
        openai_client=fake_openai,  # type: ignore[arg-type]
    )
    tool = ToolSpec(
        name="ping",
        description="ping",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "pong",
    )
    result = await client.run_tool_loop(
        [{"role": "user", "content": "hi"}],
        tools=[tool],
    )
    assert result.content == "最终答案"
    assert result.steps == 2
    assert len(calls) == 2
    # Assistant tool_call turn preserved tool_calls while cleaning dirty content.
    tool_turn = result.messages[1]
    assert tool_turn["role"] == "assistant"
    assert tool_turn["tool_calls"][0]["function"]["name"] == "ping"
    assert tool_turn["content"] is None
