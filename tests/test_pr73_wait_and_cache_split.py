"""Regression tests for PR #73: sliding debounce, director_wait state machine,
and Director/Speaker x-opencode-session prefix cache split.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from spectra.bot import SpectraBot
from spectra.config import AppConfig
from spectra.director import (
    DirectorClient,
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
)
from spectra.llm import AgentResult, LLMClient, TokenUsage
from spectra.napcat import InboundMessage
from spectra.providers import OPENCODE_SESSION_HEADER


class _ManualClock:
    """Deterministic virtual clock and sleep scheduler for debounce/timer tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now: float = start
        self._waiters: list[tuple[float, asyncio.Future[None]]] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0.0:
            await asyncio.sleep(0)
            return
        wake_at = self.now + seconds
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append((wake_at, fut))
        try:
            await fut
        finally:
            self._waiters = [
                (t, f) for (t, f) in self._waiters if f is not fut and not f.done()
            ]

    async def advance(self, seconds: float) -> None:
        target = self.now + seconds
        while True:
            due = [
                (t, f)
                for (t, f) in self._waiters
                if t <= target + 1e-9 and not f.done()
            ]
            if not due:
                break
            due.sort(key=lambda item: item[0])
            wake_at, fut = due[0]
            self.now = max(self.now, wake_at)
            if not fut.done():
                fut.set_result(None)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        self.now = max(self.now, target)
        await asyncio.sleep(0)
        await asyncio.sleep(0)


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: Any = None
        self._ts = 1_700_000_000

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append(
            {
                "group_id": group_id,
                "text": text,
                "reply_to_msg_id": kw.get("reply_to_msg_id"),
            }
        )
        self._ts += 1
        if self._ms is not None:
            uid = kw.get("self_id", "bot1") if group_id is not None else user_id
            return await self._ms.append_message(
                group_id=group_id,
                user_id=uid,
                sender_name="Spectra",
                role="assistant",
                content=text,
                created_at=self._ts,
            )
        return len(self.sent)

    async def shutdown(self) -> None:
        return None


class _FakeLLM:
    def __init__(self, reply: str = "收到啦") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def run_tool_loop(self, messages: Any, **kw: Any) -> AgentResult:
        self.calls.append({"messages": list(messages), **kw})
        return AgentResult(
            content=self.reply,
            messages=list(messages),
            steps=1,
            usage=TokenUsage(input_other=10, output=5),
        )

    async def close(self) -> None:
        return None


class _FakeDirector:
    def __init__(self, decide_fn: Any) -> None:
        self._decide_fn = decide_fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(dict(kw))
        return self._decide_fn(kw)

    async def close(self) -> None:
        return None


def _make_cfg(
    tmp_path: Path,
    *,
    group_debounce_sec: float = 0.0,
    max_batch_wait_sec: float = 8.0,
    natural_batch_debounce_sec: float = 0.3,
) -> AppConfig:
    return AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "trace": {
                "enabled": True,
                "path": str(tmp_path / "traces.jsonl"),
                "capture_payloads": True,
            },
            "napcat": {"bot_name": "Spectra"},
            "gate": {
                "private_debounce_sec": 0.0,
                "group_debounce_sec": group_debounce_sec,
                "max_batch_wait_sec": max_batch_wait_sec,
                "proactive_cooldown_sec": 0.0,
                "density_limit_enabled": False,
            },
            "director": {
                "natural_batch_debounce_sec": natural_batch_debounce_sec,
                "slow_debounce_sec": group_debounce_sec,
                "slow_max_wait_sec": max_batch_wait_sec,
                "low_signal_skip_enabled": False,
                "recall_top_k": 0,
            },
            "jev": {
                "still_fits_enabled": False,
                "low_value_check_enabled": False,
            },
            "memory": {"enabled": False},
            "stickers": {"enabled": False},
            "sleep": {"enabled": False},
        }
    )


async def _push(
    bot: SpectraBot,
    gid: str,
    uid: str,
    name: str,
    text: str,
    ts: int,
    mid: str,
    *,
    mentioned: bool = False,
) -> InboundMessage:
    assert bot.message_store is not None
    db_id = await bot.message_store.append_message(
        group_id=gid,
        user_id=uid,
        sender_name=name,
        role="user",
        content=text,
        created_at=ts,
    )
    msg = InboundMessage(db_id, mid, "bot1", gid, uid, name, text, mentioned, False, ts)
    await bot._handle_inbound_message(msg)
    return msg


def _read_traces(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "traces.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.asyncio
async def test_sliding_debounce_extends_silence_and_caps_at_max_wait(
    tmp_path: Path,
) -> None:
    """Continuous messages extend the 2.5s silence window and flush strictly at 8.0s."""
    mc = _ManualClock(start=100.0)
    cfg = _make_cfg(
        tmp_path,
        group_debounce_sec=2.5,
        max_batch_wait_sec=8.0,
        natural_batch_debounce_sec=0.3,
    )
    fire_times: list[float] = []

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        fire_times.append(mc.now)
        return DirectorResult([], DirectorDecision("ignore"), model="fake-dir")

    director = _FakeDirector(_decide)
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        # t=100.0: msg 1 -> deadline=102.5, max_deadline=108.0
        m1 = await _push(bot, "g1", "u1", "塔理", "但是", 1_700_000_000, "m1")
        await mc.advance(2.0)  # t=102.0 (before 2.5s silence)
        assert len(director.calls) == 0

        # t=102.0: msg 2 -> deadline extends to 104.5
        m2 = await _push(bot, "g1", "u1", "塔理", "我去", 1_700_000_002, "m2")
        await mc.advance(2.0)  # t=104.0 (past original 102.5, still waiting!)
        assert len(director.calls) == 0

        # t=104.0: msg 3 -> deadline extends to 106.5
        m3 = await _push(bot, "g1", "u1", "塔理", "坏了", 1_700_000_004, "m3")
        await mc.advance(2.0)  # t=106.0
        assert len(director.calls) == 0

        # t=106.0: msg 4 -> deadline capped at max_deadline=108.0 (not 108.5!)
        m4 = await _push(bot, "g1", "u1", "塔理", "我说白了", 1_700_000_006, "m4")
        await mc.advance(1.5)  # t=107.5
        assert len(director.calls) == 0

        # t=107.5: msg 5 -> still capped at max_deadline=108.0
        m5 = await _push(bot, "g1", "u1", "塔理", "这次真翻车了", 1_700_000_007, "m5")
        await mc.advance(0.5)  # t=108.0 -> MUST flush right at max_wait=8.0s
        await bot.wait_director_idle("g1")

        assert len(director.calls) == 1
        assert fire_times == [pytest.approx(108.0)]
        got_ids = [m["id"] for m in director.calls[0]["pending_messages"]]
        assert got_ids == [m1.db_id, m2.db_id, m3.db_id, m4.db_id, m5.db_id]


@pytest.mark.asyncio
async def test_director_wait_resumes_with_merged_batch_and_forbids_second_wait(
    tmp_path: Path,
) -> None:
    """Batch 1 wait -> 5s later Batch 2 -> merges [Batch1+Batch2], blocks 2nd wait."""
    mc = _ManualClock(start=200.0)
    cfg = _make_cfg(
        tmp_path,
        group_debounce_sec=0.0,
        max_batch_wait_sec=8.0,
        natural_batch_debounce_sec=0.0,
    )

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        # Deliberately return "wait" on BOTH calls to verify code-level guard
        # prevents a second wait / infinite loop.
        return DirectorResult(
            [
                DirectorMessageUpdate(m["id"], "incomplete", "none")
                for m in kw["pending_messages"]
            ],
            DirectorDecision("wait", reason="still typing"),
            model="fake-dir",
        )

    director = _FakeDirector(_decide)
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        m1 = await _push(bot, "g2", "u1", "口水怪", "@九了 @蓝莓", 1_700_000_000, "w1")
        await bot.wait_director_idle("g2")
        assert len(director.calls) == 1
        assert director.calls[0]["extra_context"] is None

        # 5s later (< 15s wait timeout), follow-up message arrives.
        await mc.advance(5.0)
        m2 = await _push(
            bot, "g2", "u1", "口水怪", "这几天有没有空", 1_700_000_005, "w2"
        )
        await bot.wait_director_idle("g2")

        assert len(director.calls) == 2
        call2 = director.calls[1]
        assert [m["id"] for m in call2["pending_messages"]] == [m1.db_id, m2.db_id]
        assert call2["extra_context"]["wait_state"]["status"] == "resumed_after_wait"

        # Advance well past 15s: MUST NOT re-trigger a 3rd evaluation because
        # the 2nd wait was force-downgraded to ignore!
        await mc.advance(30.0)
        await bot.wait_director_idle("g2")
        assert len(director.calls) == 2

    traces = _read_traces(tmp_path)
    assert len(traces) == 2
    assert traces[0]["skip_reason"] == "director_wait"
    assert traces[1]["skip_reason"] == "director_ignore"
    assert traces[1]["reason"] == "director_wait_exhausted"


@pytest.mark.asyncio
async def test_director_wait_timeout_triggers_final_evaluation_without_loop(
    tmp_path: Path,
) -> None:
    """Batch 1 wait -> 15s silent -> auto wait_timeout final eval, no 2nd wait."""
    mc = _ManualClock(start=300.0)
    cfg = _make_cfg(
        tmp_path,
        group_debounce_sec=0.0,
        max_batch_wait_sec=8.0,
        natural_batch_debounce_sec=0.0,
    )

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        extra = kw.get("extra_context") or {}
        ws = extra.get("wait_state") or {}
        if ws.get("status") == "wait_timeout":
            # Reply on final timeout evaluation.
            return DirectorResult(
                [],
                DirectorDecision(
                    "reply",
                    target_msg_id=int(kw["pending_messages"][-1]["id"]),
                    should_quote=True,
                    reason="timeout final reply",
                ),
                model="fake-dir",
            )
        return DirectorResult([], DirectorDecision("wait"), model="fake-dir")

    director = _FakeDirector(_decide)
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM("我来凑个数！"),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        m1 = await _push(bot, "g3", "u1", "小明", "开房差一人", 1_700_000_000, "t1")
        await bot.wait_director_idle("g3")
        assert len(director.calls) == 1
        assert len(adapter.sent) == 0

        # At 14s: still waiting.
        await mc.advance(14.0)
        assert len(director.calls) == 1

        # At 15s: timeout fires automatically and triggers final evaluation.
        await mc.advance(1.0)
        await bot.wait_director_idle("g3")
        assert len(director.calls) == 2
        call2 = director.calls[1]
        assert [m["id"] for m in call2["pending_messages"]] == [m1.db_id]
        assert call2["extra_context"]["wait_state"]["status"] == "wait_timeout"
        assert "已等待超时无后续补充" in call2["extra_context"]["wait_state"]["note"]
        assert len(adapter.sent) == 1
        assert adapter.sent[0]["text"] == "我来凑个数！"

        # Advance another 30s: no further calls.
        await mc.advance(30.0)
        await bot.wait_director_idle("g3")
        assert len(director.calls) == 2


@pytest.mark.asyncio
async def test_director_wait_timeout_downgrades_repeated_wait_to_ignore(
    tmp_path: Path,
) -> None:
    """If Director still outputs wait on wait_timeout, code forces ignore and stops."""
    mc = _ManualClock(start=400.0)
    cfg = _make_cfg(
        tmp_path,
        group_debounce_sec=0.0,
        max_batch_wait_sec=8.0,
        natural_batch_debounce_sec=0.0,
    )
    director = _FakeDirector(
        lambda kw: DirectorResult([], DirectorDecision("wait"), model="fake-dir")
    )
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        await _push(bot, "g4", "u1", "小明", "等等...", 1_700_000_000, "t2")
        await bot.wait_director_idle("g4")
        assert len(director.calls) == 1

        await mc.advance(15.0)
        await bot.wait_director_idle("g4")
        assert len(director.calls) == 2

        await mc.advance(60.0)
        await bot.wait_director_idle("g4")
        assert len(director.calls) == 2

    traces = _read_traces(tmp_path)
    assert traces[-1]["skip_reason"] == "director_ignore"
    assert traces[-1]["reason"] == "director_wait_exhausted"


@pytest.mark.asyncio
async def test_director_and_speaker_split_opencode_session_header(
    tmp_path: Path,
) -> None:
    """Director uses spectra:director:group:<gid> header; Speaker uses group:<gid>;
    both record model_calls.session_key == group:<gid>.
    """
    captured_headers: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sess_hdr = request.headers.get(OPENCODE_SESSION_HEADER, "")
        body = json.loads(request.content.decode("utf-8"))
        # Distinguish Director (response_format json_object) vs Speaker.
        if body.get("response_format", {}).get("type") == "json_object":
            captured_headers.append(("director", sess_hdr))
            payload = {
                "id": "cmpl-dir",
                "model": "dir-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "message_updates": [],
                                    "decision": {
                                        "addressee": "open_to_group",
                                        "action": "reply",
                                        "target_msg_id": 1,
                                        "should_quote": False,
                                        "effort": "low",
                                        "reply_brief": {
                                            "intent": "engage",
                                            "direction": "简短接一句",
                                            "avoid": "",
                                        },
                                        "reason": "ok",
                                    },
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        else:
            captured_headers.append(("speaker", sess_hdr))
            payload = {
                "id": "cmpl-spk",
                "model": "spk-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "哈喽呀"},
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 10},
            }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(_handler)
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "trace": {
                "enabled": True,
                "path": str(tmp_path / "traces.jsonl"),
                "capture_payloads": True,
            },
            "napcat": {"bot_name": "Spectra"},
            "llm": {
                "base_url": "https://opencode.ai/zen/go/v1",
                "api_key": "test-key",
                "model": "spk-model",
            },
            "director": {
                "base_url": "https://opencode.ai/zen/go/v1",
                "api_key": "test-key",
                "model": "dir-model",
                "natural_batch_debounce_sec": 0.0,
                "recall_top_k": 0,
            },
            "gate": {
                "private_debounce_sec": 0.0,
                "group_debounce_sec": 0.0,
                "proactive_cooldown_sec": 0.0,
                "density_limit_enabled": False,
            },
            "jev": {
                "still_fits_enabled": False,
                "low_value_check_enabled": False,
            },
            "memory": {"enabled": False},
            "stickers": {"enabled": False},
            "sleep": {"enabled": False},
        }
    )

    async with httpx.AsyncClient(transport=transport) as http_client:
        dir_client = DirectorClient(
            cfg.director,
            jev_config=cfg.jev,
            llm_config=cfg.llm,
            http_client=http_client,
        )
        openai_client = AsyncOpenAI(
            api_key="test-key",
            base_url="https://opencode.ai/inference/go/openai/v1",
            http_client=http_client,
        )
        llm_client = LLMClient(cfg.llm, openai_client=openai_client)
        adapter = _FakeAdapter()
        bot = SpectraBot(
            cfg,
            adapter=adapter,
            llm_client=llm_client,
            director_client=dir_client,
        )
        async with bot:
            adapter._ms = bot.message_store
            await _push(
                bot,
                "665360915",
                "u1",
                "小明",
                "今天晚上一起玩什么游戏",
                1_700_000_000,
                "c1",
            )
            await bot.wait_director_idle("665360915")

            assert len(adapter.sent) == 1
            assert captured_headers == [
                ("director", "spectra:director:group:665360915"),
                ("speaker", "group:665360915"),
                ("speaker", "spectra:critic:group:665360915"),
            ]

            assert bot.model_call_store is not None
            calls = bot.model_call_store.list_calls(
                session_key="group:665360915", limit=10
            )
            scenes = {c["scene"] for c in calls}
            assert {"director", "chat_reply"} <= scenes
            assert all(c["session_key"] == "group:665360915" for c in calls)


@pytest.mark.asyncio
async def test_director_wait_defers_topic_crud_until_final_evaluation(
    tmp_path: Path,
) -> None:
    """Round 1 wait skips topic CRUD so Round 2 can reassign or promote_new cleanly."""
    mc = _ManualClock(start=500.0)
    cfg = _make_cfg(
        tmp_path,
        group_debounce_sec=0.0,
        max_batch_wait_sec=8.0,
        natural_batch_debounce_sec=0.0,
    )
    cfg.director.topic_promote_min_messages = 2

    t1_id = 0
    t2_id = 0

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        pending = kw["pending_messages"]
        extra = kw.get("extra_context") or {}
        ws = extra.get("wait_state") or {}
        if ws.get("status") == "resumed_after_wait":
            if any("建新题" in m["content"] for m in pending):
                seeds = tuple(int(m["id"]) for m in pending)
                return DirectorResult(
                    [
                        DirectorMessageUpdate(
                            int(pending[-1]["id"]),
                            "complete",
                            "promote_new",
                            title="续接新话题",
                            summary="完整语境新建话题",
                            seed_msg_ids=seeds,
                        )
                    ],
                    DirectorDecision("ignore"),
                    model="fake-dir",
                )
            return DirectorResult(
                [
                    DirectorMessageUpdate(
                        int(m["id"]), "complete", "assign", topic_id=t2_id
                    )
                    for m in pending
                ],
                DirectorDecision("ignore"),
                model="fake-dir",
            )
        # Round 1: speculative assign to t1_id alongside action="wait".
        return DirectorResult(
            [
                DirectorMessageUpdate(
                    int(m["id"]), "incomplete", "assign", topic_id=t1_id
                )
                for m in pending
            ],
            DirectorDecision("wait"),
            model="fake-dir",
        )

    director = _FakeDirector(_decide)
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot.message_store is not None
        assert bot.topic_store is not None

        # Seed two active topics T1 and T2 in group g5.
        seed_a = await bot.message_store.append_message(
            group_id="g5",
            user_id="u0",
            sender_name="路人",
            role="user",
            content="旧话题1a",
            created_at=1_700_000_000,
        )
        seed_b = await bot.message_store.append_message(
            group_id="g5",
            user_id="u0",
            sender_name="路人",
            role="user",
            content="旧话题1b",
            created_at=1_700_000_001,
        )
        t1 = await bot.topic_store.promote_topic(
            "group:g5",
            [seed_a, seed_b],
            title="话题1",
            summary="旧话题1",
            current_seq=2,
            min_messages=2,
            now=1_700_000_001,
        )
        assert t1 is not None
        t1_id = t1.id

        seed_c = await bot.message_store.append_message(
            group_id="g5",
            user_id="u0",
            sender_name="路人",
            role="user",
            content="旧话题2a",
            created_at=1_700_000_002,
        )
        seed_d = await bot.message_store.append_message(
            group_id="g5",
            user_id="u0",
            sender_name="路人",
            role="user",
            content="旧话题2b",
            created_at=1_700_000_003,
        )
        t2 = await bot.topic_store.promote_topic(
            "group:g5",
            [seed_c, seed_d],
            title="话题2",
            summary="旧话题2",
            current_seq=4,
            min_messages=2,
            now=1_700_000_003,
        )
        assert t2 is not None
        t2_id = t2.id

        # Case A: Round 1 wait + assign(T1) defers CRUD; Round 2 reassigns T2.
        m1 = await _push(bot, "g5", "u1", "小明", "其实我觉得", 1_700_000_010, "c1")
        await bot.wait_director_idle("g5")
        rec1 = await bot.message_store.get_message(m1.db_id)
        assert rec1 is not None and rec1.topic_id is None

        await mc.advance(5.0)
        m2 = await _push(bot, "g5", "u1", "小明", "还是聊话题2吧", 1_700_000_015, "c2")
        await bot.wait_director_idle("g5")
        rec1_after = await bot.message_store.get_message(m1.db_id)
        rec2_after = await bot.message_store.get_message(m2.db_id)
        assert rec1_after is not None and rec1_after.topic_id == t2_id
        assert rec2_after is not None and rec2_after.topic_id == t2_id

        # Case B: Round 1 wait + assign(T1) must NOT block Round 2 promote_new.
        m3 = await _push(bot, "g5", "u2", "小红", "突然想到", 1_700_000_020, "c3")
        await bot.wait_director_idle("g5")
        rec3 = await bot.message_store.get_message(m3.db_id)
        assert rec3 is not None and rec3.topic_id is None

        await mc.advance(4.0)
        m4 = await _push(bot, "g5", "u2", "小红", "建新题聊聊吧", 1_700_000_024, "c4")
        await bot.wait_director_idle("g5")
        active = await bot.topic_store.list_active_topics("group:g5")
        promoted = next((t for t in active if t.title == "续接新话题"), None)
        assert promoted is not None
        rec3_after = await bot.message_store.get_message(m3.db_id)
        rec4_after = await bot.message_store.get_message(m4.db_id)
        assert rec3_after is not None and rec3_after.topic_id == promoted.id
        assert rec4_after is not None and rec4_after.topic_id == promoted.id


@pytest.mark.asyncio
async def test_nightly_reset_cancels_held_wait_batch_and_timer_cleanly(
    tmp_path: Path,
) -> None:
    """Nightly reset cancels pending held_batch and 15s timer cleanly."""
    mc = _ManualClock(start=600.0)
    cfg = _make_cfg(
        tmp_path,
        group_debounce_sec=0.0,
        max_batch_wait_sec=8.0,
        natural_batch_debounce_sec=0.0,
    )
    director = _FakeDirector(
        lambda kw: DirectorResult([], DirectorDecision("wait"), model="fake-dir")
    )
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot.session_store is not None
        # Ensure session exists so nightly reset processes group:g7.
        await bot.session_store.get_or_create("group:g7")
        await _push(bot, "g7", "u1", "小明", "睡前说半句", 1_700_000_000, "n1")
        await bot.wait_director_idle("g7")
        assert len(director.calls) == 1
        assert "g7" in bot._director_states
        assert bot._director_states["g7"].held_wait_timer is not None

        await bot.run_nightly_context_reset_once(now_ts=1_700_000_005, force=True)
        await asyncio.sleep(0)
        assert "g7" not in bot._director_states

        # Advancing well past 15s MUST NOT trigger a stale wait_timeout evaluation.
        await mc.advance(30.0)
        await bot.wait_director_idle("g7")
        assert len(director.calls) == 1
