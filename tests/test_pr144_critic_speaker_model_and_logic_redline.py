"""Tests for PR #144: Critic Gate follows resolved Speaker model/preset by default
and adds logical coherence redline #6.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_CRITIC_GATE_PROMPT,
    HOT_RELOAD_DIRECTOR_FIELDS,
    AppConfig,
    DirectorConfig,
    LLMConfig,
    ModelPresetConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.director import DirectorDecision, DirectorResult, ReplyBrief
from spectra.gate import GateDecision
from spectra.llm import LLMClient, LLMClientPool, LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.model_transport import ModelHttpTransport
from spectra.napcat import InboundMessage

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeAdapter:
    def __init__(self, *, dry_run: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None
        self._dry_run = dry_run
        self.wall_ts = 1_766_560_805

    def is_dry_run(
        self, group_id: str | None = None, user_id: str | None = None
    ) -> bool:
        del group_id, user_id
        return self._dry_run

    def is_group_muted(self, group_id: str) -> bool:
        del group_id
        return False

    def consume_unmute_anchor(self, group_id: str) -> Any:
        del group_id
        return None

    async def send_reply(self, text: str, **kw: Any) -> int | None:
        self.sent.append({"text": text, **kw})
        if self._ms is not None:
            return await self._ms.append_message(
                group_id=kw.get("group_id"),
                user_id=kw.get("self_id") or kw.get("user_id") or "99999",
                sender_name="星芽",
                role="assistant",
                content=text,
                created_at=self.wall_ts,
                is_dry_run=self._dry_run,
            )
        return None

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _FakeDirectorClient:
    def __init__(self, effort: str = "default") -> None:
        self.is_configured = True
        self._effort = effort

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        pm = kwargs["pending_messages"][-1]
        return DirectorResult(
            message_updates=[],
            decision=DirectorDecision(
                action="reply",
                addressee="open_to_group",
                target_msg_id=int(pm["id"]),
                should_quote=False,
                effort=self._effort,  # type: ignore[arg-type]
                reason="测试主动插话",
                reply_brief=ReplyBrief(intent="react", avoid=""),
            ),
            model="fake-director",
            latency_ms=4.0,
        )

    async def close(self) -> None:
        return None


class _RecordingBaseLLMClient:
    """Global fallback LLM client used to assert routing & override behavior."""

    def __init__(
        self,
        *,
        model: str = "global-default-model",
        reply_text: str = "全局默认草稿",
        critic_content: str = '{"verdict": "PASS", "reason": "自然"}',
    ) -> None:
        self.config = SimpleNamespace(model=model)
        self._config = self.config
        self._usage_callback = None
        self.reply_text = reply_text
        self.critic_content = critic_content
        self.tool_loop_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    def set_usage_callback(self, callback: Any) -> None:
        self._usage_callback = callback

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.tool_loop_calls.append({"messages": messages, "kwargs": kwargs})
        return SimpleNamespace(
            content=self.reply_text,
            model=self.config.model,
            steps=1,
            tool_calls=[],
            usage=TokenUsage(input_other=40, input_cached=0, output=10, reasoning=0),
            messages=list(messages)
            + [{"role": "assistant", "content": self.reply_text}],
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.complete_calls.append({"messages": messages, "kwargs": kwargs})
        return LLMResponse(
            content=self.critic_content,
            model=self.config.model,
            usage=TokenUsage(input_other=20, input_cached=0, output=10),
        )

    async def close(self) -> None:
        return None


def _make_inbound(
    db_id: int,
    *,
    group_id: str = "100101",
    user_id: str = "20001",
    sender_name: str = "小甲",
    content: str = "刚打完这局差点翻车",
    ts: int = 1_766_560_800,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=f"plat_{db_id}",
        self_id="99999",
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=False,
        starts_with_at_other=False,
        timestamp=ts,
    )


# ---------------------------------------------------------------------------
# 1. Anthropic native preset: Speaker + Critic both route through pooled client
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_critic_gate_follows_anthropic_native_speaker_preset(
    tmp_path: Path,
) -> None:
    seen_requests: list[tuple[httpx.Request, dict[str, Any]]] = []

    def _anthropic_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((request, body))
        if len(seen_requests) == 1:
            # Speaker turn
            return httpx.Response(
                200,
                json={
                    "id": "msg_speaker_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-6",
                    "content": [{"type": "text", "text": "因为输了所以才差点翻车"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 120, "output_tokens": 18},
                },
            )
        # Critic Gate turn
        return httpx.Response(
            200,
            json={
                "id": "msg_critic_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "content": [
                    {
                        "type": "text",
                        "text": '{"verdict": "DROP", "reason": "因果倒置且逻辑不通"}',
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 80, "output_tokens": 16},
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_anthropic_handler))
    transport = ModelHttpTransport(http_client=mock_http)

    cfg = AppConfig()
    cfg.db.path = tmp_path / "anthropic_critic.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.trace.capture_payloads = True
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.critic_gate_enabled = True
    assert cfg.director.critic_gate_reasoning_effort == ""
    cfg.llm.base_url = "https://global-openai.example/v1"
    cfg.llm.api_key = "sk-global"
    cfg.llm.model = "global-openai-model"
    cfg.llm.presets = {
        "claude-sonnet-5-6": ModelPresetConfig(
            name="Claude Native",
            base_url="https://api.anthropic.example/v1",
            api_key="sk-anthropic-test",
            model="claude-sonnet-5-6",
            api_format="anthropic",
            default_effort="",
            high_effort="",
        )
    }
    cfg.llm.session_preset_overrides = {"group:100101": "claude-sonnet-5-6"}

    global_llm = _RecordingBaseLLMClient(model="global-openai-model")
    adapter = _FakeAdapter()
    dir_client = _FakeDirectorClient(effort="default")

    def _preset_factory(resolved_cfg: LLMConfig) -> LLMClient:
        return LLMClient(
            resolved_cfg,
            http_transport=transport,
            usage_callback=global_llm._usage_callback,
        )

    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=global_llm,  # type: ignore[arg-type]
        director_client=dir_client,  # type: ignore[arg-type]
    )
    try:
        async with bot:
            adapter._ms = bot.message_store
            bot._llm_pool = LLMClientPool(
                cfg.llm,
                base_client=global_llm,  # type: ignore[arg-type]
                usage_callback=global_llm._usage_callback,
                client_factory=_preset_factory,
            )
            assert bot.message_store is not None
            assert bot.trace_payload_store is not None
            assert bot.usage_store is not None
            assert bot.model_call_store is not None

            mid, _ = await bot.message_store.append_message_with_seq(
                group_id="100101",
                user_id="20001",
                sender_name="小甲",
                role="user",
                content="刚打完这局差点翻车",
                created_at=1_766_560_800,
            )
            await bot._process_director_batch_body(
                "100101",
                (_make_inbound(mid, group_id="100101"),),
                trace_id="tr_anth_critic",
            )

            # Global fallback client was NEVER touched
            assert global_llm.tool_loop_calls == []
            assert global_llm.complete_calls == []

            # Both Speaker and Critic hit native Anthropic /v1/messages
            assert len(seen_requests) == 2
            speaker_req, speaker_body = seen_requests[0]
            critic_req, critic_body = seen_requests[1]
            assert speaker_req.url.path == "/v1/messages"
            assert critic_req.url.path == "/v1/messages"
            assert speaker_body["model"] == "claude-sonnet-5-6"
            assert critic_body["model"] == "claude-sonnet-5-6"

            # Critic has NO injected thinking param and uses max_tokens=1024
            assert "thinking" not in critic_body
            assert critic_body["max_tokens"] == 1024

            # Critic uses fresh persona-free messages (no Speaker history pollution)
            critic_sys_blocks = critic_body.get("system") or []
            critic_sys_text = (
                "\n".join(b.get("text", "") for b in critic_sys_blocks)
                if isinstance(critic_sys_blocks, list)
                else str(critic_sys_blocks)
            )
            assert "Critic Gate" in critic_sys_text
            assert "6. 主客体或因果关系弄反" in critic_sys_text
            assert len(critic_body["messages"]) == 1
            assert critic_body["messages"][0]["role"] == "user"
            assert "因为输了所以才差点翻车" in str(
                critic_body["messages"][0]["content"]
            )

            # Draft was dropped and delivery.critic_gate records model + preset_id
            assert adapter.sent == []
            rec = await bot.trace_payload_store.get_payload("tr_anth_critic")
            assert rec is not None
            deliv = rec["payload"]["delivery"]
            assert deliv["skip_reason"] == "cancelled_critic"
            cg = deliv["critic_gate"]
            assert cg["verdict"] == "DROP"
            assert cg["degraded"] is False
            assert cg["model"] == "claude-sonnet-5-6"
            assert cg["model_preset_id"] == "claude-sonnet-5-6"

            # Usage & model_calls record scene="critic_gate"
            usage_rows = await bot.db.fetchall(  # type: ignore[union-attr]
                "SELECT scene, model, session_key FROM model_usage_hourly"
            )
            critic_usage = [r for r in usage_rows if r["scene"] == "critic_gate"]
            assert len(critic_usage) == 1
            assert critic_usage[0]["model"] == "claude-sonnet-5-6"
            assert critic_usage[0]["session_key"] == "group:100101"

            bot.model_call_store.flush()
            call_rows = bot.model_call_store.list_calls(scene="critic_gate")
            assert len(call_rows) == 1
            assert call_rows[0]["role_label"] == "critic_gate"
            assert call_rows[0]["model"] == "claude-sonnet-5-6"
    finally:
        await mock_http.aclose()


# ---------------------------------------------------------------------------
# 2. OpenAI-compatible preset: Speaker high effort never leaks to Critic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_critic_gate_uses_preset_default_effort_not_speaker_high(
    tmp_path: Path,
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_1",
                    "object": "chat.completion",
                    "model": "deepseek-reasoner",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "可以看看抓包日志里的重连间隔",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_2",
                "object": "chat.completion",
                "model": "deepseek-reasoner",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                '{"verdict": "PASS", "reason": "有具体排查抓手"}'
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 60,
                    "completion_tokens": 15,
                    "total_tokens": 75,
                },
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_openai_handler))
    fake_openai = openai.AsyncOpenAI(
        api_key="sk-preset-oa",
        base_url="https://preset-oa.example/v1",
        http_client=mock_http,
    )

    cfg = AppConfig()
    cfg.db.path = tmp_path / "oa_preset.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.trace.capture_payloads = True
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.critic_gate_enabled = True
    cfg.director.critic_gate_reasoning_effort = ""
    cfg.llm.presets = {
        "deepseek-preset": ModelPresetConfig(
            name="DeepSeek Preset",
            base_url="https://preset-oa.example/v1",
            api_key="sk-preset-oa",
            model="deepseek-reasoner",
            api_format="openai",
            default_effort="low",
            high_effort="high",
        )
    }
    cfg.llm.session_preset_overrides = {"group:100202": "deepseek-preset"}

    global_llm = _RecordingBaseLLMClient(model="global-model")
    adapter = _FakeAdapter()
    # Director requests effort="high" for the Speaker turn!
    dir_client = _FakeDirectorClient(effort="high")

    def _preset_factory(resolved_cfg: LLMConfig) -> LLMClient:
        return LLMClient(
            resolved_cfg,
            openai_client=fake_openai,
            usage_callback=global_llm._usage_callback,
        )

    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=global_llm,  # type: ignore[arg-type]
        director_client=dir_client,  # type: ignore[arg-type]
    )
    try:
        async with bot:
            adapter._ms = bot.message_store
            bot._llm_pool = LLMClientPool(
                cfg.llm,
                base_client=global_llm,  # type: ignore[arg-type]
                usage_callback=global_llm._usage_callback,
                client_factory=_preset_factory,
            )
            assert bot.message_store is not None
            assert bot.trace_payload_store is not None

            mid, _ = await bot.message_store.append_message_with_seq(
                group_id="100202",
                user_id="20002",
                sender_name="小乙",
                role="user",
                content="连海外 API 一直超时咋查",
                created_at=1_766_560_800,
            )
            await bot._process_director_batch_body(
                "100202",
                (
                    _make_inbound(
                        mid, group_id="100202", content="连海外 API 一直超时咋查"
                    ),
                ),
                trace_id="tr_oa_preset",
            )

            assert len(seen_bodies) == 2
            speaker_body, critic_body = seen_bodies
            # Speaker used preset high_effort="high"
            assert speaker_body["reasoning_effort"] == "high"
            # Critic used preset default_effort="low" (NOT "high") and max_tokens=1024
            assert critic_body["reasoning_effort"] == "low"
            assert critic_body["max_tokens"] == 1024
            assert len(adapter.sent) == 1

            rec = await bot.trace_payload_store.get_payload("tr_oa_preset")
            assert rec is not None
            cg = rec["payload"]["delivery"]["critic_gate"]
            assert cg["verdict"] == "PASS"
            assert cg["degraded"] is False
            assert cg["model"] == "deepseek-reasoner"
            assert cg["model_preset_id"] == "deepseek-preset"
    finally:
        await fake_openai.close()
        await mock_http.aclose()


# ---------------------------------------------------------------------------
# 3. Unbound Dry-Run session: fallback to global client + explicit effort override
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured_effort", "expected_override"),
    [
        ("", None),
        ("none", "none"),
    ],
)
async def test_critic_gate_unbound_dry_run_fallback_and_explicit_effort_override(
    tmp_path: Path,
    configured_effort: str,
    expected_override: str | None,
) -> None:
    case_dir = tmp_path / f"effort_{configured_effort or 'empty'}"
    case_dir.mkdir(parents=True, exist_ok=True)

    cfg = AppConfig()
    cfg.db.path = case_dir / "bot.db"
    cfg.trace.path = case_dir / "traces.jsonl"
    cfg.trace.capture_payloads = True
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.critic_gate_enabled = True
    cfg.director.critic_gate_reasoning_effort = configured_effort  # type: ignore[assignment]
    cfg.llm.default_effort = "medium"

    global_llm = _RecordingBaseLLMClient(
        model="global-deepseek",
        reply_text="这波有点意思",
        critic_content='{"verdict": "PASS", "reason": "自然"}',
    )
    adapter = _FakeAdapter(dry_run=True)
    dir_client = _FakeDirectorClient(effort="default")

    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=global_llm,  # type: ignore[arg-type]
        director_client=dir_client,  # type: ignore[arg-type]
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None

        mid, _ = await bot.message_store.append_message_with_seq(
            group_id="100303",
            user_id="20003",
            sender_name="小丙",
            role="user",
            content="干跑群测试消息",
            created_at=1_766_560_800,
            is_dry_run=True,
        )
        await bot._process_director_batch_body(
            "100303",
            (_make_inbound(mid, group_id="100303", content="干跑群测试消息"),),
            trace_id="tr_dry_run",
        )

        assert len(global_llm.tool_loop_calls) == 1
        assert len(global_llm.complete_calls) == 1
        kw = global_llm.complete_calls[0]["kwargs"]
        assert kw["effort"] == "default"
        assert kw["reasoning_effort_override"] == expected_override
        assert kw["max_tokens"] == 1024
        assert kw["scene"] == "critic_gate"
        assert kw["role_label"] == "critic_gate"
        assert kw["session_key"] == "spectra:critic:group:100303"

        rec = await bot.trace_payload_store.get_payload("tr_dry_run")
        assert rec is not None
        cg = rec["payload"]["delivery"]["critic_gate"]
        assert cg["verdict"] == "PASS"
        assert cg["model"] == "global-deepseek"
        assert cg["model_preset_id"] == "default"


# ---------------------------------------------------------------------------
# 4. Fail-open (timeout / error / parse_error), CancelledError & no-effort client
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_critic_gate_failopen_metadata_cancelled_and_legacy_client_compat(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "failopen.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.director.critic_gate_timeout_sec = 1.0

    bot = SpectraBot(cfg, adapter=_FakeAdapter())
    async with bot:
        msg = _make_inbound(1, group_id="100404")
        decision = GateDecision(
            should_reply=True,
            effort="default",
            reason="director",
            session_key="group:100404",
            group_id="100404",
            user_id="20001",
            self_id="99999",
            messages=(msg,),
            batch_mentioned=False,
            reply_to_msg_id=None,
            shadow=False,
            decision_latency_ms=1.0,
            trace_id="tr_failopen",
        )

        # (a) Timeout -> fail-open with configured model & model_preset_id
        class _SlowClient:
            _config = SimpleNamespace(model="slow-preset-model")

            async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
                del messages, kwargs
                await asyncio.sleep(5.0)
                return LLMResponse(content='{"verdict": "DROP", "reason": "late"}')

        res_to = await bot._run_pre_send_critic_gate(
            decision=decision,
            group_id="100404",
            up_to_id=1,
            session_dry_run=False,
            target_msg=msg,
            draft_for_check="测试草稿",
            llm_client=_SlowClient(),
            model_preset_id="slow-preset",
        )
        assert res_to["verdict"] == "PASS"
        assert res_to["degraded"] is True
        assert "TimeoutError" in str(res_to["error"])
        assert res_to["model"] == "slow-preset-model"
        assert res_to["model_preset_id"] == "slow-preset"

        # (b) Runtime error -> fail-open with configured model & model_preset_id
        class _ErrorClient:
            config = SimpleNamespace(model="err-preset-model")

            async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
                del messages, kwargs
                raise RuntimeError("upstream 503")

        res_err = await bot._run_pre_send_critic_gate(
            decision=decision,
            group_id="100404",
            up_to_id=1,
            session_dry_run=False,
            target_msg=msg,
            draft_for_check="测试草稿",
            llm_client=_ErrorClient(),
            model_preset_id="err-preset",
        )
        assert res_err["verdict"] == "PASS"
        assert res_err["degraded"] is True
        assert "RuntimeError" in str(res_err["error"])
        assert res_err["model"] == "err-preset-model"
        assert res_err["model_preset_id"] == "err-preset"

        # (c) Unparseable output -> fail-open with response model & model_preset_id
        class _BadJsonClient:
            config = SimpleNamespace(model="bad-json-config-model")

            async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
                del messages, kwargs
                return LLMResponse(
                    content="not json at all", model="bad-json-resp-model"
                )

        res_parse = await bot._run_pre_send_critic_gate(
            decision=decision,
            group_id="100404",
            up_to_id=1,
            session_dry_run=False,
            target_msg=msg,
            draft_for_check="测试草稿",
            llm_client=_BadJsonClient(),
            model_preset_id="parse-preset",
        )
        assert res_parse["verdict"] == "PASS"
        assert res_parse["degraded"] is True
        assert res_parse["error"] == "parse_error"
        assert res_parse["model"] == "bad-json-resp-model"
        assert res_parse["model_preset_id"] == "parse-preset"

        # (d) asyncio.CancelledError must propagate (never swallowed)
        class _CancelledClient:
            config = SimpleNamespace(model="cancel-model")

            async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
                del messages, kwargs
                raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await bot._run_pre_send_critic_gate(
                decision=decision,
                group_id="100404",
                up_to_id=1,
                session_dry_run=False,
                target_msg=msg,
                draft_for_check="测试草稿",
                llm_client=_CancelledClient(),
                model_preset_id="cancel-preset",
            )

        # (e) Legacy fake client without `effort` parameter works cleanly
        class _NoEffortClient:
            config = SimpleNamespace(model="legacy-client-model")

            async def complete(
                self,
                messages: Any,
                *,
                session_key: str | None = None,
                scene: str = "",
                role_label: str = "",
                reasoning_effort_override: str | None = None,
                timeout_sec: float | None = None,
                max_tokens: int | None = None,
            ) -> LLMResponse:
                del messages, session_key, scene, role_label
                del reasoning_effort_override, timeout_sec
                assert max_tokens == 1024
                return LLMResponse(
                    content='{"verdict": "PASS", "reason": "兼容"}',
                    model="legacy-client-model",
                )

        res_legacy = await bot._run_pre_send_critic_gate(
            decision=decision,
            group_id="100404",
            up_to_id=1,
            session_dry_run=False,
            target_msg=msg,
            draft_for_check="测试草稿",
            llm_client=_NoEffortClient(),
            model_preset_id="legacy-preset",
        )
        assert res_legacy["verdict"] == "PASS"
        assert res_legacy["degraded"] is False
        assert res_legacy["model"] == "legacy-client-model"
        assert res_legacy["model_preset_id"] == "legacy-preset"


# ---------------------------------------------------------------------------
# 5. Config defaults, redline #6, hot-reload & config.example.json sync
# ---------------------------------------------------------------------------


def test_pr144_config_defaults_redline_6_and_config_example_sync(
    tmp_path: Path,
) -> None:
    # Redline #6 + all 5 existing redlines + strict JSON output contract
    for needle in (
        "1. 复述刚发生的事或图里数字",
        "2. AI 味生造比喻或脱口秀式尴尬金句",
        "3. 群里没人提自己设定时",
        "4. 面对长段子/梗图/黑话没真正 get 到笑点",
        "5. 突然插进群聊显得莫名其妙",
        (
            "6. 主客体或因果关系弄反、逻辑不通、同义反复，"
            "或凭猜测断言不熟悉的游戏机制或领域规则，"
            "或声称/答应做了自己做不到的事（如看过视频、打开未抓取的链接、连麦语音、线下到场）。\n"
        ),
        '{"verdict": "PASS" | "DROP", "reason": "15字内理由"}',
    ):
        assert needle in DEFAULT_CRITIC_GATE_PROMPT

    cfg = DirectorConfig()
    assert cfg.critic_gate_reasoning_effort == ""
    cfg_none = DirectorConfig(critic_gate_reasoning_effort="  NONE  ")
    assert cfg_none.critic_gate_reasoning_effort == "none"
    assert (
        DirectorConfig(critic_gate_reasoning_effort="   ").critic_gate_reasoning_effort
        == ""
    )

    assert "critic_gate_reasoning_effort" in HOT_RELOAD_DIRECTOR_FIELDS
    base = AppConfig()
    updated = base.model_copy(deep=True)
    updated.director.critic_gate_reasoning_effort = "low"
    assert config_change_requires_restart(base, updated) is False

    # config.example.json must be byte-identical to save_config(AppConfig())
    repo_root = Path(__file__).resolve().parent.parent
    generated = tmp_path / "config.example.json"
    save_config(AppConfig(), generated)
    assert (repo_root / "config.example.json").read_bytes() == generated.read_bytes()


def test_pr144_webui_format_enum_label_for_empty_and_reasoning_efforts() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    webui_js = (repo_root / "spectra" / "static" / "webui.js").as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{ formatEnumLabel }} from "{webui_js}";

assert.equal(formatEnumLabel(""), "默认 / 留空 (default)");
assert.equal(formatEnumLabel("none"), "关闭 (none)");
assert.equal(formatEnumLabel("minimal"), "极低 (minimal)");
assert.equal(formatEnumLabel("low"), "低 (low)");
assert.equal(formatEnumLabel("medium"), "中 (medium)");
assert.equal(formatEnumLabel("high"), "高 (high)");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
