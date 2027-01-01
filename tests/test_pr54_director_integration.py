"""Integration & regression tests for PR #54 Director pipeline."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import SpectraBot
from spectra.config import AppConfig, SessionConfig, config_change_requires_restart
from spectra.director import DirectorDecision, DirectorMessageUpdate, DirectorResult
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.napcat import InboundMessage


class _FakeLLM:
    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = list(replies or ["收到啦~"])
        self.calls: list[list[dict[str, Any]]] = []
        self.complete_calls: list[list[dict[str, Any]]] = []
        self.gate_ev: asyncio.Event | None = None
        self.start_ev: asyncio.Event | None = None

    async def run_tool_loop(self, msgs: list[dict[str, Any]], **_: Any) -> AgentResult:
        self.calls.append([dict(m) for m in msgs])
        if self.start_ev:
            self.start_ev.set()
        if self.gate_ev:
            await self.gate_ev.wait()
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return AgentResult(
            content=text,
            messages=[*msgs, {"role": "assistant", "content": text}],
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=40, output=15),
        )

    async def complete(self, msgs: list[dict[str, Any]], **kw: Any) -> LLMResponse:
        self.complete_calls.append([dict(m) for m in msgs])
        op = {
            "action": "add",
            "kind": "fact",
            "content": "小明最近在玩空洞骑士丝之歌",
            "owner_user_id": "u1",
            "visibility": "group_only",
            "confidence": 0.9,
        }
        body: dict[str, Any] = (
            {"memory_ops": [op], "jargon_ops": []}
            if kw.get("scene") == "memory_extract"
            else {"group_note": None, "user_notes": []}
        )
        return LLMResponse(content=json.dumps(body, ensure_ascii=False))

    async def close(self) -> None:
        return None


class _FakeDir:
    def __init__(self, fn: Any) -> None:
        self._fn, self.calls, self.is_configured = fn, [], True

    def set_usage_callback(self, cb: Any) -> None:
        return None

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(kw)
        r = self._fn(kw)
        return await r if asyncio.iscoroutine(r) else r

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: Any = None
        self._ts = 1_700_000_000

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append({"text": text, "reply_to_msg_id": kw.get("reply_to_msg_id")})
        self._ts += 1
        uid = kw.get("self_id", "bot1") if group_id is not None else user_id
        return await self._ms.append_message(
            group_id=group_id,
            user_id=uid,
            sender_name="Spectra",
            role="assistant",
            content=text,
            created_at=self._ts,
        )

    async def shutdown(self) -> None:
        return None


@dataclass
class _Stub:
    db_id: int
    timestamp: int
    content: str = "x"
    sender_name: str = "小明"
    user_id: str = "u1"


def _cfg(tmp: Path, **kw: Any) -> AppConfig:
    pdir = tmp / "prompts"
    pdir.mkdir(exist_ok=True)
    (pdir / "default.md").write_text("你是群聊小助手 Spectra。", encoding="utf-8")
    return AppConfig.model_validate(
        {
            "db": {"path": str(tmp / "bot.db")},
            "vision": {"enabled": False},
            "llm": {"api_key": "k", "model": "m"},
            "jev": {"enabled": False, "still_fits_enabled": False},
            "gate": {"private_debounce_sec": 0.0, "group_debounce_sec": 0.0},
            "session": {
                "prompts_dir": str(pdir),
                "group_context_max_messages": kw.get("max_msgs", 200),
                "group_context_keep_messages": kw.get("keep_msgs", 25),
                "group_idle_reset_no_active_hours": kw.get("no_active_h", 3.0),
                "group_idle_reset_hard_hours": kw.get("hard_h", 6.0),
            },
            "memory": {"profile_synthesis_enabled": False},
            "stickers": {"enabled": False},
            "trace": {"path": str(tmp / "traces.jsonl")},
            "sleep": {"enabled": False},
            "director": {
                "topic_expire_messages": kw.get("expire_msgs", 50),
                "natural_batch_debounce_sec": 0.0,
                "low_signal_skip_enabled": False,
                "recall_top_k": 0,
            },
        }
    )


def _bot(cfg: AppConfig, llm: Any, d: Any, ad: Any, **kw: Any) -> SpectraBot:
    return SpectraBot(cfg, llm_client=llm, director_client=d, adapter=ad, **kw)


async def _add(
    bot: SpectraBot, gid: str | None, uid: str, name: str, txt: str, ts: int, mid: str
) -> int:
    assert bot.message_store
    kw = dict(
        group_id=gid,
        user_id=uid,
        sender_name=name,
        role="user",
        content=txt,
        created_at=ts,
        platform_message_id=mid,
    )
    return await bot.message_store.append_message(**kw)


async def _push(
    bot: SpectraBot,
    gid: str | None,
    uid: str,
    name: str,
    txt: str,
    ts: int,
    mid: str,
    at: bool = False,
) -> InboundMessage:
    db_id = await _add(bot, gid, uid, name, txt, ts, mid)
    msg = InboundMessage(db_id, mid, "bot1", gid, uid, name, txt, at, False, ts)
    await bot._handle_inbound_message(msg)
    return msg


def test_pr54_config_validation_and_hot_reload() -> None:
    cfg = AppConfig()
    s = cfg.session
    assert (s.group_context_max_messages, s.group_context_keep_messages) == (200, 25)
    assert (s.group_idle_reset_no_active_hours, s.group_idle_reset_hard_hours) == (
        3.0,
        6.0,
    )
    assert cfg.director.natural_batch_debounce_sec == 0.3
    with pytest.raises(ValueError):
        SessionConfig(group_context_max_messages=20, group_context_keep_messages=20)
    with pytest.raises(ValueError):
        SessionConfig(
            group_idle_reset_no_active_hours=5.0, group_idle_reset_hard_hours=4.0
        )
    after = cfg.model_copy(deep=True)
    for k, v in (
        ("group_context_max_messages", 150),
        ("group_context_keep_messages", 20),
        ("group_idle_reset_no_active_hours", 2.0),
        ("group_idle_reset_hard_hours", 5.0),
    ):
        setattr(after.session, k, v)
    after.director.natural_batch_debounce_sec = 0.0
    assert config_change_requires_restart(cfg, after) is False


async def test_director_always_on_group_and_private_zero_regression(
    tmp_path: Path,
) -> None:
    cfg, llm, ad = _cfg(tmp_path), _FakeLLM(), _FakeAdapter()
    d = _FakeDir(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(
                "reply",
                target_msg_id=int(kw["pending_messages"][-1]["id"]),
                should_quote=False,
            ),
        )
    )
    async with _bot(cfg, llm, d, ad) as bot:
        ad._ms = bot.message_store
        await _push(bot, None, "u1", "小明", "你好", 1_700_000_000, "p1", True)
        await asyncio.sleep(0.05)
        assert not d.calls and len(ad.sent) == 1
        await _push(bot, "g1", "u1", "小明", "大家好呀", 1_700_000_010, "g1m1", False)
        await bot.wait_director_idle("g1")
        assert len(d.calls) == 1 and len(ad.sent) == 2
        await _push(bot, None, "u1", "小明", "再聊一句", 1_700_000_020, "p2", True)
        await asyncio.sleep(0.05)
        assert len(d.calls) == 1 and len(ad.sent) == 3


async def test_director_full_pipeline_batch_quote_trace_archive(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, expire_msgs=5)
    llm, ad = _FakeLLM(["丝之歌太期待了！", "带引号回复你"]), _FakeAdapter()

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        p, u_ids, a = (
            kw["pending_messages"],
            kw["unassigned_msg_ids"],
            kw["active_topics"],
        )
        last, txt = p[-1], p[-1]["content"]
        if "丝之歌" in txt and not a:
            seeds = tuple(u_ids) + tuple(m["id"] for m in p)
            upd = DirectorMessageUpdate(
                last["id"],
                "complete",
                "promote_new",
                title="丝之歌讨论",
                summary="讨论丝之歌进度",
                seed_msg_ids=seeds,
            )
            return DirectorResult(
                [upd],
                DirectorDecision("reply", last["id"], False, ("顺着聊丝之歌",)),
                model="fake-dir",
            )
        if "等等" in txt:
            return DirectorResult(
                [DirectorMessageUpdate(last["id"], "incomplete", "none")],
                DirectorDecision("wait"),
                model="fake-dir",
            )
        if "引用我" in txt and a:
            upd = DirectorMessageUpdate(
                last["id"], "complete", "assign", topic_id=a[0]["id"]
            )
            return DirectorResult(
                [upd],
                DirectorDecision(
                    "reply",
                    last["id"],
                    True,
                    ("回应BOSS难度",),
                    addressee="to_self",
                ),
                model="fake-dir",
            )
        return DirectorResult(
            [DirectorMessageUpdate(m["id"], "complete", "none") for m in p],
            DirectorDecision("ignore"),
            model="fake-dir",
        )

    d = _FakeDir(_decide)
    async with _bot(cfg, llm, d, ad) as bot:
        ad._ms = bot.message_store
        assert bot.topic_store and bot.consolidator
        assert bot.memory_store and bot.trace_payload_store

        m1 = await _push(bot, "g1", "u1", "小明", "空洞骑士好玩", 1_700_000_001, "m1")
        await bot.wait_director_idle("g1")
        m2 = await _push(bot, "g1", "u2", "小红", "也在等续作", 1_700_000_002, "m2")
        await bot.wait_director_idle("g1")
        assert len(ad.sent) == 0

        m3 = await _push(bot, "g1", "u1", "小明", "丝之歌啥时出", 1_700_000_003, "m3")
        await bot.wait_director_idle("g1")
        assert len(ad.sent) == 1 and ad.sent[0]["reply_to_msg_id"] is None

        topics = await bot.topic_store.list_active_topics("group:g1")
        assert len(topics) == 1 and topics[0].bot_reply_count == 1
        topic = topics[0]
        tids = {r.id for r in await bot.topic_store.get_topic_messages("g1", topic.id)}
        assert {m1.db_id, m2.db_id, m3.db_id} <= tids
        t1 = llm.calls[0]
        assert t1[0]["role"] == "system" and "（聊着：丝之歌讨论）" in t1[-1]["content"]
        assert "空洞骑士好玩" in t1[1]["content"] and "也在等续作" in t1[1]["content"]
        # PR #80: legacy reply_aspects fallback is removed; target & topic title remain.
        assert "顺着聊丝之歌" not in t1[-1]["content"]
        assert "候选消息：#3 小明" in t1[-1]["content"]

        await _push(bot, "g1", "u2", "小红", "等等我刚想说", 1_700_000_004, "m4")
        await bot.wait_director_idle("g1")
        assert len(ad.sent) == 1

        llm.start_ev, llm.gate_ev = asyncio.Event(), asyncio.Event()
        await _push(bot, "g1", "u2", "小红", "引用我聊聊BOSS", 1_700_000_005, "m5")
        await llm.start_ev.wait()
        await _push(bot, "g1", "u1", "小明", "哈哈1", 1_700_000_006, "m6")
        await _push(bot, "g1", "u2", "小红", "哈哈2", 1_700_000_007, "m7")
        llm.gate_ev.set()
        await bot.wait_director_idle("g1")
        assert len(ad.sent) == 2 and ad.sent[1]["reply_to_msg_id"] == "m5"
        assert len(d.calls[-1]["pending_messages"]) == 2
        t2 = llm.calls[1]
        assert t2[0] == t1[0] and "<system-reminder>" not in t2[1]["content"]
        assert "<system-reminder>" in t2[-1]["content"]

        for i in range(5):
            await _push(bot, "g1", "u2", "小红", f"灌水{i}", 1_700_000_020 + i, f"p{i}")
            await bot.wait_director_idle("g1")
        await bot.consolidator.flush()
        done_t = await bot.topic_store.get_topic(topic.id)
        assert done_t and done_t.status == "archived" and done_t.consolidated
        mems = await bot.memory_store.list_active_memories(group_id="g1", limit=10)
        assert any("丝之歌" in m.content for m in mems)

        raw = (tmp_path / "traces.jsonl").read_text("utf-8").splitlines()
        rows = [json.loads(ln) for ln in raw if ln.strip()]
        assert {"director_wait", "director_ignore"} <= {
            r.get("skip_reason") for r in rows
        }
        wrow = next(r for r in rows if r.get("skip_reason") == "director_wait")
        saved = await bot.trace_payload_store.get_payload(wrow["trace_id"])
        assert saved and saved["payload"]["director"]["decision"]["action"] == "wait"


async def test_silent_topic_archive_consolidates_hippocampus(tmp_path: Path) -> None:
    cfg, llm, ad = _cfg(tmp_path, expire_msgs=5), _FakeLLM(["x"]), _FakeAdapter()

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        if last["content"] == "触发建话题" and not kw["active_topics"]:
            seeds = tuple(kw["unassigned_msg_ids"]) + (last["id"],)
            upd = DirectorMessageUpdate(
                last["id"],
                topic_op="promote_new",
                title="静默话题",
                summary="自聊",
                seed_msg_ids=seeds,
            )
            return DirectorResult([upd], DirectorDecision("ignore"))
        return DirectorResult([], DirectorDecision("ignore"))

    async with _bot(cfg, llm, _FakeDir(_decide), ad) as bot:
        ad._ms = bot.message_store
        assert bot.topic_store and bot.consolidator
        for i, txt in enumerate(("铺垫1", "铺垫2", "触发建话题"), 1):
            await _push(bot, "g2", "u1", "小明", txt, 1_700_000_000 + i, f"s{i}")
            await bot.wait_director_idle("g2")
        tps = await bot.topic_store.list_active_topics("group:g2")
        assert not ad.sent and len(tps) == 1 and tps[0].bot_reply_count == 0
        for i in range(5):
            await _push(bot, "g2", "u2", "小红", f"别聊{i}", 1_700_000_100 + i, f"o{i}")
            await bot.wait_director_idle("g2")
        await bot.consolidator.flush()
        done_t = await bot.topic_store.get_topic(tps[0].id)
        assert (
            done_t
            and done_t.status == "archived"
            and done_t.consolidated
            and llm.complete_calls
        )


async def test_block_compaction_and_two_tier_idle_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_msgs=10, keep_msgs=3, no_active_h=3.0, hard_h=6.0)
    llm, ad = _FakeLLM(), _FakeAdapter()
    noop = _FakeDir(lambda kw: DirectorResult([], DirectorDecision("ignore")))
    async with _bot(cfg, llm, noop, ad) as bot:
        assert bot.session_store and bot.topic_store
        t0 = 1_700_000_000
        ids = [
            await _add(bot, "g3", "u1", "小明", f"消息{i}", t0 + i, f"c{i}")
            for i in range(11)
        ]
        tp = await bot.topic_store.promote_topic(
            "group:g3", ids[:3], title="咖啡推荐", summary="冷萃拿铁", current_seq=11
        )
        assert tp is not None
        prep = bot.session_store.prepare_director_group_context

        async def _p(mid: int, ts: int, tps: list[Any]) -> Any:
            return await prep(
                session_key="group:g3",
                group_id="g3",
                batch_messages=[_Stub(mid, ts)],
                active_topics=tps,
            )

        st0 = await _p(ids[0], t0, [tp])
        assert st0.reset_reason == "initial" and st0.session.window_start_id == ids[0]

        st1 = await _p(ids[-1], t0 + 10, [tp])
        assert st1.reset_reason == "block_compact" and st1.compacted
        assert st1.session.window_start_id == ids[-3]
        assert "咖啡推荐" in st1.session.compacted_prefix_summary
        assert len(llm.calls) == 0 and len(llm.complete_calls) == 0

        built = await bot.session_store.build_director_group_messages(
            session=st1.session, group_id="g3", system_prompt="人设", up_to_id=ids[-1]
        )
        assert built[0]["role"] == "system" and "咖啡推荐" in built[0]["content"]
        assert not any("已了解前情提要" in str(m.get("content", "")) for m in built)

        # Bot silent >6h, but recent human chatter 60s ago -> must NOT idle_hard
        ts_recent = t0 + 10 + 7 * 3600
        await _add(bot, "g3", "u2", "小红", "一直在聊", ts_recent - 60, "act1")
        m_act = await _add(bot, "g3", "u1", "小明", "叫你啦", ts_recent, "act2")
        assert (await _p(m_act, ts_recent, [tp])).reset_reason == "continue"

        for label, hrs, tps, expect in (
            ("4h", 11, [tp], "continue"),
            ("10h", 17, [tp], "idle_hard"),
            ("13h", 20, [], "idle_no_active"),
        ):
            ts = t0 + 10 + hrs * 3600
            mid = await _add(bot, "g3", "u1", "小明", label, ts, label)
            st = await _p(mid, ts, tps)
            assert st.reset_reason == expect
            if expect == "idle_hard":
                assert st.session.window_start_id == mid
                assert "咖啡推荐" in st.session.compacted_prefix_summary
            elif expect == "idle_no_active":
                assert st.session.window_start_id == mid
                assert st.session.compacted_prefix_summary == ""


async def test_nightly_reset_archives_topics_and_clears_stage_b(tmp_path: Path) -> None:
    cfg, hook, closed_eps = _cfg(tmp_path), [], []
    noop = _FakeDir(lambda kw: DirectorResult([], DirectorDecision("ignore")))

    async def _on_ep(ep: Any) -> None:
        closed_eps.append(ep)

    async with _bot(
        cfg,
        _FakeLLM(),
        noop,
        _FakeAdapter(),
        on_topic_archived=hook.append,
        on_episode_closed=_on_ep,
    ) as bot:
        assert bot.session_store and bot.topic_store and bot.db
        ids = [
            await _add(bot, "g9", "u1", "小明", f"深夜{i}", 1_700_000_000 + i, f"n{i}")
            for i in range(3)
        ]
        tp = await bot.topic_store.promote_topic(
            "group:g9", ids, title="深夜技术聊", summary="讨论缓存", current_seq=3
        )
        assert tp is not None
        ctx_st = await bot.session_store.prepare_director_group_context(
            session_key="group:g9",
            group_id="g9",
            batch_messages=[_Stub(ids[-1], 1_700_000_003)],
            active_topics=[tp],
        )
        assert ctx_st.session.episode_start_id == 0
        await bot.db.execute(
            "UPDATE sessions SET compacted_prefix_summary='旧前情' "
            "WHERE session_key='group:g9'"
        )
        report = await bot.run_nightly_context_reset_once(
            now_ts=1_700_020_000, force=True
        )
        assert report and report.groups_reset == 1
        assert report.episodes_closed == 0 and closed_eps == []
        assert len(hook) == 1 and hook[0].end_reason == "nightly_reset"
        assert await bot.topic_store.list_active_topics("group:g9") == []
        assert (
            await bot.session_store.get_or_create("group:g9")
        ).compacted_prefix_summary == ""
