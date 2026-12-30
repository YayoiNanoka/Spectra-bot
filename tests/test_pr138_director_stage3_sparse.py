"""Tests for PR #138: Stage-3 dynamic JSON diet & sparse message_updates output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import (
    SpectraBot,
    _build_director_active_topic,
    _slim_director_group_rhythm,
)
from spectra.config import AppConfig
from spectra.db import Database
from spectra.director import (
    _SCHEMA_BLOCK,
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
    ReplyBrief,
    parse_director_response,
)
from spectra.llm import AgentResult, TokenUsage
from spectra.memory import MemorySearchHit
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.topics import TopicStore


class _FakeClock:
    def __init__(self, start: float = 10_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self._ms: MessageStore | None = None

    async def send_group_message(self, group_id: str, text: str, **_: Any) -> str:
        self.sent.append((group_id, text))
        return f"pm_sent_{len(self.sent)}"

    async def send_private_message(self, user_id: str, text: str, **_: Any) -> str:
        self.sent.append((user_id, text))
        return f"pm_sent_{len(self.sent)}"

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None = None,
        user_id: str = "",
        **_: Any,
    ) -> str:
        self.sent.append((group_id or user_id, text))
        return f"pm_sent_{len(self.sent)}"

    def is_dry_run(self, group_id: str | None = None, **_: Any) -> bool:
        return False

    async def shutdown(self) -> None:
        return None


class _FakeLLM:
    def __init__(self, reply: str = "好耶，这个有意思") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def run_tool_loop(self, msgs: list[dict[str, Any]], **_: Any) -> AgentResult:
        self.calls.append([dict(m) for m in msgs])
        return AgentResult(
            content=self.reply,
            messages=[*msgs, {"role": "assistant", "content": self.reply}],
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=10, output=10),
        )

    async def close(self) -> None:
        return None


class _FakeDirector:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(dict(kw))
        return self._fn(kw)

    async def close(self) -> None:
        return None


def _inbound(
    db_id: int,
    *,
    group_id: str = "g138",
    user_id: str = "u1",
    sender_name: str = "小明",
    content: str = "你好",
    message_id: str = "",
    reply_to_message_id: str | None = None,
    is_mentioned_bot: bool = False,
    starts_with_at_other: bool = False,
    ts: int = 1_700_000_100,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=message_id or f"pm_{db_id}",
        group_id=group_id,
        user_id=user_id,
        self_id="99999",
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=is_mentioned_bot,
        starts_with_at_other=starts_with_at_other,
        timestamp=ts,
        reply_to_message_id=reply_to_message_id,
    )


def test_schema_block_sparse_contract_and_reason_before_action() -> None:
    assert "布尔字段缺省即 `false`" in _SCHEMA_BLOCK
    assert "`reply_to`" in _SCHEMA_BLOCK
    assert '"message_updates":[]' in _SCHEMA_BLOCK
    assert "summary_update" in _SCHEMA_BLOCK
    lines = [ln for ln in _SCHEMA_BLOCK.splitlines() if '"action"' in ln]
    assert len(lines) == 2
    for ln in lines:
        assert ln.index('"reason"') < ln.index('"action"')


def test_slim_helpers_group_rhythm_and_active_topic() -> None:
    # Not in backoff, no last reply -> minimal dict
    slim_idle = _slim_director_group_rhythm(
        {
            "recent_replies_in_window": 0,
            "density_window_sec": 600,
            "proactive_used_this_hour": 1,
            "proactive_max_per_hour": 10,
            "sec_since_last_reply": None,
            "hourly_used": 1,
            "hourly_limit": 10,
            "hourly_remaining": 9,
            "in_unanswered_backoff": False,
        }
    )
    assert slim_idle == {"hourly_remaining": 9}

    # In backoff with last reply -> includes sec_since_last_reply & backoff fields only
    slim_backoff = _slim_director_group_rhythm(
        {
            "recent_replies_in_window": 3,
            "density_window_sec": 600,
            "proactive_used_this_hour": 2,
            "proactive_max_per_hour": 10,
            "sec_since_last_reply": 45,
            "hourly_used": 2,
            "hourly_limit": 10,
            "hourly_remaining": 8,
            "in_unanswered_backoff": True,
            "backoff_remaining_sec": 600,
        }
    )
    assert slim_backoff == {
        "hourly_remaining": 8,
        "sec_since_last_reply": 45,
        "in_unanswered_backoff": True,
        "backoff_remaining_sec": 600,
    }

    @dataclass
    class _FakeTopic:
        id: int
        title: str
        summary: str
        participants: tuple[str, ...]
        msg_count: int
        last_msg_seq: int | None
        bot_reply_count: int
        last_bot_seq: int | None

    t_unparticipated = _FakeTopic(
        id=1,
        title="午饭",
        summary="讨论吃啥",
        participants=("甲", "乙", "丙", "丁", "戊", "己"),
        msg_count=12,
        last_msg_seq=20,
        bot_reply_count=0,
        last_bot_seq=None,
    )
    item1 = _build_director_active_topic(t_unparticipated, current_seq=25)
    assert item1 == {
        "id": 1,
        "title": "午饭",
        "summary": "讨论吃啥",
        "participants": ["丙", "丁", "戊", "己"],
        "msgs_since_last": 5,
    }
    assert "msg_count" not in item1
    assert "last_msg_seq" not in item1
    assert "self_participated" not in item1
    assert "msgs_since_self_reply" not in item1

    t_participated = _FakeTopic(
        id=2,
        title="游戏",
        summary="联机打本",
        participants=("甲", "乙"),
        msg_count=5,
        last_msg_seq=24,
        bot_reply_count=2,
        last_bot_seq=22,
    )
    item2 = _build_director_active_topic(t_participated, current_seq=25)
    assert item2 == {
        "id": 2,
        "title": "游戏",
        "summary": "联机打本",
        "participants": ["甲", "乙"],
        "msgs_since_last": 1,
        "self_participated": True,
        "msgs_since_self_reply": 3,
    }


def test_parse_director_response_sparse_and_legacy_compat() -> None:
    # 1. Sparse empty message_updates + ignore
    sparse_empty = parse_director_response(
        {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "reason": "纯水",
                "action": "ignore",
            },
        }
    )
    assert sparse_empty is not None
    updates, dec = sparse_empty
    assert updates == []
    assert dec.action == "ignore"
    assert dec.addressee == "open_to_group"
    assert dec.reason == "纯水"

    # 2. Sparse assign without summary_update / title / summary / seed_msg_ids
    sparse_assign = parse_director_response(
        {
            "message_updates": [{"msg_id": 101, "topic_op": "assign", "topic_id": 7}],
            "decision": {
                "addressee": "open_to_group",
                "reason": "有意思的细节",
                "action": "reply",
                "target_msg_id": 101,
                "should_quote": False,
                "effort": "low",
                "reply_brief": {"intent": "react", "focus": "", "avoid": ""},
            },
        }
    )
    assert sparse_assign is not None
    upd_list, dec2 = sparse_assign
    assert len(upd_list) == 1
    assert upd_list[0] == DirectorMessageUpdate(
        msg_id=101,
        topic_op="assign",
        topic_id=7,
        summary_update=None,
        title=None,
        summary=None,
        seed_msg_ids=(),
    )
    assert dec2.action == "reply" and dec2.target_msg_id == 101

    # 3. Sparse promote_new without null keys
    sparse_promote = parse_director_response(
        {
            "message_updates": [
                {
                    "msg_id": 105,
                    "topic_op": "promote_new",
                    "title": "新番",
                    "summary": "聊四月新番",
                    "seed_msg_ids": [103, 104, 105],
                }
            ],
            "decision": {
                "addressee": "open_to_group",
                "reason": "先看",
                "action": "ignore",
            },
        }
    )
    assert sparse_promote is not None
    assert sparse_promote[0][0].topic_op == "promote_new"
    assert sparse_promote[0][0].seed_msg_ids == (103, 104, 105)

    # 4. Legacy full format with topic_op="none", null keys, and []
    legacy = parse_director_response(
        {
            "message_updates": [
                {
                    "msg_id": 101,
                    "topic_op": "none",
                    "topic_id": None,
                    "summary_update": None,
                    "title": None,
                    "summary": None,
                    "seed_msg_ids": [],
                }
            ],
            "decision": {
                "addressee": "open_to_group",
                "reason": "水群",
                "action": "ignore",
            },
        }
    )
    assert legacy is not None
    assert len(legacy[0]) == 1
    assert legacy[0][0].topic_op == "none"

    # 5. Missing message_updates key still parses cleanly
    missing_updates = parse_director_response(
        {
            "decision": {
                "addressee": "open_to_group",
                "reason": "省略了更新列表",
                "action": "ignore",
            }
        }
    )
    assert missing_updates is not None
    assert missing_updates[0] == []


@pytest.mark.asyncio
async def test_apply_director_updates_preserves_summary_when_omitted(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "topics.db")
    await db.connect()
    try:
        ms = MessageStore(db)
        ts = TopicStore(db)
        await ms.init()
        await ts.init()

        m1 = await ms.append_message(
            group_id="g1", user_id="u1", sender_name="甲", role="user", content="a"
        )
        m2 = await ms.append_message(
            group_id="g1", user_id="u2", sender_name="乙", role="user", content="b"
        )
        m3 = await ms.append_message(
            group_id="g1", user_id="u3", sender_name="丙", role="user", content="c"
        )
        topic = await ts.promote_topic(
            "group:g1",
            [m1, m2],
            title="原话题",
            summary="原始精准摘要",
            current_seq=2,
            min_messages=2,
            now=1_700_000_010,
        )
        assert topic is not None

        parsed = parse_director_response(
            {
                "message_updates": [
                    {"msg_id": m3, "topic_op": "assign", "topic_id": topic.id}
                ],
                "decision": {
                    "addressee": "open_to_group",
                    "reason": "无转折",
                    "action": "ignore",
                },
            }
        )
        assert parsed is not None
        res = await ts.apply_director_updates(
            "group:g1",
            parsed[0],
            current_seq=3,
            msg_meta={m3: {"group_seq": 3, "sender_name": "丙", "is_bot": False}},
            allowed_assign_msg_ids={m3},
            now=1_700_000_020,
        )
        assert res.assigned_msg_ids == [m3]
        updated = await ts.get_topic(topic.id)
        assert updated is not None
        assert updated.summary == "原始精准摘要"
        assert updated.msg_count == 3
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_stage3_payload_diet_and_speaker_full_memory_passthrough(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    ts0 = 1_700_000_000

    captured_director_ctx: list[dict[str, Any]] = []

    def _dir_fn(kw: dict[str, Any]) -> DirectorResult:
        target_id = int(kw["pending_messages"][-1]["id"])
        return DirectorResult(
            message_updates=[],
            decision=DirectorDecision(
                action="reply",
                addressee="open_to_group",
                target_msg_id=target_id,
                should_quote=False,
                effort="default",
                reason="接一句",
                reply_brief=ReplyBrief(intent="react", focus="", avoid=""),
            ),
        )

    fake_dir = _FakeDirector(_dir_fn)
    fake_llm = _FakeLLM("好耶")
    adapter = _FakeAdapter()

    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        napcat={"dry_run": False, "bot_name": "小鲸鱼"},
        gate={
            "proactive_max_per_hour": 10,
            "proactive_cooldown_sec": 0.0,
            "density_limit_enabled": False,
        },
        sleep={"enabled": False},
        director={
            "natural_batch_debounce_sec": 0.0,
            "unassigned_window_messages": 10,
            "recall_top_k": 5,
            "critic_gate_enabled": False,
        },
        memory={"enabled": True},
        embedding={
            "base_url": "http://127.0.0.1:9",
            "api_key": "test-key",
            "model": "test-emb",
        },
    )

    async with SpectraBot(
        cfg,
        llm_client=fake_llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        director_client=fake_dir,  # type: ignore[arg-type]
        clock_fn=clock,
        sleep_fn=clock.sleep,
        wall_clock_fn=lambda: float(ts0 + 2000),
    ) as bot:
        assert bot.message_store is not None
        assert bot.topic_store is not None
        assert bot.memory_store is not None
        adapter._ms = bot.message_store
        gid = "g138"

        # Seed 3 long memories: Director gets 2x60 while Speaker gets all 3 full.
        bot.memory_store._embedding_client = None
        long_mems = [
            f"minecraft_raid 联机游戏记忆{i}：" + ("测试内容很长" * 20)
            for i in range(1, 4)
        ]
        seeded_hits: list[MemorySearchHit] = []
        for idx, mem_txt in enumerate(long_mems):
            mem_id = await bot.memory_store.add_memory(
                kind="event",
                content=mem_txt,
                visibility="group_only",
                source_group_id=gid,
                now=ts0 + idx,
            )
            item = await bot.memory_store.get_memory(mem_id)
            assert item is not None
            seeded_hits.append(
                MemorySearchHit(
                    item=item,
                    vector_score=0.9 - idx * 0.1,
                    rerank_score=None,
                )
            )

        async def _fake_embed_queries(texts: Any, **_kw: Any) -> list[Any]:
            return [None for _ in texts]

        async def _fake_search_memories(_q: str, **_kw: Any) -> list[MemorySearchHit]:
            return list(seeded_hits)

        bot.memory_store.embed_query_texts = _fake_embed_queries  # type: ignore[method-assign]
        bot.memory_store.search_memories = _fake_search_memories  # type: ignore[method-assign]

        # Seed 10 older unassigned messages with distinct senders (>8 members)
        # so some fall outside history_window_messages=6 into unassigned_older!
        older_ids: list[int] = []
        long_unassigned_text = "超长历史未归类消息内容" * 10
        for i in range(10):
            mid = await bot.message_store.append_message(
                group_id=gid,
                user_id=f"u_{i}",
                sender_name=f"群友{i:02d}",
                role="user",
                content=long_unassigned_text if i == 0 else f"闲聊消息{i}",
                created_at=ts0 + i,
                platform_message_id=f"pm_old_{i}",
            )
            older_ids.append(mid)

        # Anchor Director Stage-2 history after older_ids[0] so older_ids[0]
        # (unassigned, >60 chars) lands in unassigned_older!
        bot._director_window_start_id[gid] = older_ids[1]

        # Promote a topic with 6 participants (no bot reply yet)
        t_rec = await bot.topic_store.promote_topic(
            f"group:{gid}",
            older_ids[1:7],
            title="六人话题",
            summary="六人讨论",
            current_seq=10,
            min_messages=2,
            now=ts0 + 20,
        )
        assert t_rec is not None

        # Pending batch:
        # m_a: plain message replying to older_ids[-1] -> reply_to=<db_id>
        # m_b: mentions bot, replying to unresolvable platform id -> reply_to omitted
        m_a_id = await bot.message_store.append_message(
            group_id=gid,
            user_id="u_a",
            sender_name="阿甲",
            role="user",
            content="minecraft_raid 联机游戏走起",
            created_at=ts0 + 100,
            platform_message_id="pm_a",
            reply_to_message_id="pm_old_9",
        )
        m_b_id = await bot.message_store.append_message(
            group_id=gid,
            user_id="u_b",
            sender_name="阿乙",
            role="user",
            content="小鲸鱼 minecraft_raid 联机游戏一起吗",
            created_at=ts0 + 102,
            platform_message_id="pm_b",
            reply_to_message_id="pm_nonexistent",
        )
        # Just-sent assistant reply with id > m_b_id ("晚于整批")
        await bot.message_store.append_message(
            group_id=gid,
            user_id="99999",
            sender_name="小鲸鱼",
            role="assistant",
            content="刚刚发过一条回复",
            created_at=ts0 + 105,
        )

        # Spy on _handle_trigger_locked to verify full memories reach Speaker.
        orig_trigger = bot._handle_trigger_locked

        async def _spy_trigger(decision: Any, **kwargs: Any) -> Any:
            if "director_ctx" in kwargs and kwargs["director_ctx"] is not None:
                captured_director_ctx.append(dict(kwargs["director_ctx"]))
            return await orig_trigger(decision, **kwargs)

        bot._handle_trigger_locked = _spy_trigger  # type: ignore[method-assign]

        batch = (
            _inbound(
                m_a_id,
                group_id=gid,
                user_id="u_a",
                sender_name="阿甲",
                content="minecraft_raid 联机游戏走起",
                message_id="pm_a",
                reply_to_message_id="pm_old_9",
                ts=ts0 + 100,
            ),
            _inbound(
                m_b_id,
                group_id=gid,
                user_id="u_b",
                sender_name="阿乙",
                content="小鲸鱼 minecraft_raid 联机游戏一起吗",
                message_id="pm_b",
                reply_to_message_id="pm_nonexistent",
                is_mentioned_bot=False,
                ts=ts0 + 102,
            ),
        )
        await bot._process_director_batch_body(gid, batch, trace_id="tr_138")

        assert len(fake_dir.calls) == 1
        kw = fake_dir.calls[0]

        # 1. pending_messages diet
        p_a, p_b = kw["pending_messages"]
        assert p_a["id"] == m_a_id
        assert p_a["reply_to"] == older_ids[-1]
        for forbidden in (
            "group_seq",
            "user_id",
            "reply_to_message_id",
            "is_mentioned_bot",
            "starts_with_at_other",
            "mentions_bot_name",
            "mentioned_other_names",
            "sender_is_bot",
            "reply_to_is_bot",
            "continues_at_other",
        ):
            assert forbidden not in p_a

        assert p_b["id"] == m_b_id
        assert "is_mentioned_bot" not in p_b
        assert p_b["mentions_bot_name"] is True
        assert "reply_to" not in p_b
        assert "reply_to_message_id" not in p_b
        assert "group_seq" not in p_b
        assert "user_id" not in p_b

        # 2. active_topics diet
        assert len(kw["active_topics"]) == 1
        t_item = kw["active_topics"][0]
        assert len(t_item["participants"]) == 4
        assert "msgs_since_last" in t_item
        assert "msg_count" not in t_item
        assert "last_msg_seq" not in t_item
        assert "self_participated" not in t_item
        assert "msgs_since_self_reply" not in t_item

        # 3. group_rhythm diet
        rhythm = kw["group_rhythm"]
        assert rhythm["hourly_remaining"] == 10
        for dropped in (
            "proactive_used_this_hour",
            "proactive_max_per_hour",
            "hourly_used",
            "hourly_limit",
            "density_window_sec",
            "recent_replies_in_window",
            "in_unanswered_backoff",
            "backoff_remaining_sec",
            "sec_since_last_reply",
        ):
            assert dropped not in rhythm

        # 4. just_sent_self_replies diet
        assert len(kw["just_sent_self_replies"]) == 1
        js = kw["just_sent_self_replies"][0]
        assert js["note"] == "晚于整批"
        assert len(js["note"]) <= 15
        assert "group_seq" not in js
        assert "created_at" not in js

        # 5. unassigned_messages diet (group_seq dropped, content <= 60 chars)
        assert kw["unassigned_messages"]
        for um in kw["unassigned_messages"]:
            assert "group_seq" not in um
            assert len(um["content"]) <= 60

        # 6. recalled_memories capped at 2 x 60 for Director, FULL for Speaker!
        dir_mems = kw["recalled_memories"]
        assert len(dir_mems) == 2
        assert all(len(m) <= 60 for m in dir_mems)

        assert len(captured_director_ctx) == 1
        spk_mems = captured_director_ctx[0]["recalled_memories"]
        assert len(spk_mems) == 3
        assert all(len(m) > 60 for m in spk_mems)
        assert len(captured_director_ctx[0]["recalled_memory_hits"]) == 3

        # 7. active_other_members capped at 8
        assert len(kw["active_other_members"]) <= 8
