"""Unit and integration tests for spectra.diary and Jev diary worth scoring."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from spectra.bot import SpectraBot
from spectra.config import AppConfig, JevConfig
from spectra.db import Database
from spectra.diary import (
    DailyDiaryRecord,
    DiaryManager,
    DiaryStore,
    build_hourly_digest,
    build_read_diary_tool,
    diary_date_for_dt,
    diary_window_bounds,
)
from spectra.gate import GateDecision
from spectra.jev import JevClient
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.memory import MemoryStore
from spectra.messages import MessageRecord, MessageStore
from spectra.napcat import InboundMessage
from spectra.personas import PersonaStore

TZ = ZoneInfo("Asia/Shanghai")


def _ts(y: int, m: int, d: int, h: int, mn: int = 0) -> int:
    return int(datetime(y, m, d, h, mn, tzinfo=TZ).timestamp())


class _FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []
        self.tool_loop_calls: list[dict[str, Any]] = []

    async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        text = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(content=text, model="fake-llm", usage=TokenUsage())

    async def run_tool_loop(
        self, messages: Any, *, tools: Any = (), **kwargs: Any
    ) -> AgentResult:
        self.tool_loop_calls.append(
            {"messages": [dict(m) for m in messages], "tools": list(tools)}
        )
        msgs = [*messages, {"role": "assistant", "content": "收到啦"}]
        return AgentResult(content="收到啦", messages=msgs, steps=1, usage=TokenUsage())

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_reply(self, text: str, **kwargs: Any) -> None:
        self.sent.append({"text": text, **kwargs})

    async def shutdown(self) -> None:
        return None


async def _msg(
    s: MessageStore,
    gid: str | None,
    uid: str,
    name: str,
    text: str,
    ts: int,
    role: str = "user",
) -> int:
    return await s.append_message(
        group_id=gid,
        user_id=uid,
        sender_name=name,
        role=role,  # type: ignore[arg-type]
        content=text,
        created_at=ts,
    )


def test_diary_day_boundary_and_hourly_digest() -> None:
    dt_pre = datetime(2026, 5, 10, 3, 59, tzinfo=TZ)
    dt_cut = datetime(2026, 5, 10, 4, 0, tzinfo=TZ)
    assert diary_date_for_dt(dt_pre, 4, 0) == "2026-05-09"
    assert diary_date_for_dt(dt_cut, 4, 0) == "2026-05-10"
    bounds = diary_window_bounds("2026-05-09", tz=TZ, settle_hour=4, settle_minute=0)
    assert bounds == (_ts(2026, 5, 9, 4, 0), _ts(2026, 5, 10, 4, 0))

    t0 = _ts(2026, 5, 9, 20, 0)
    recs = [
        MessageRecord(
            i + 1, "100", f"u{i}", f"群友{i}", "user", f"消息{i}", t0 + i * 60
        )
        for i in range(6)
    ]
    recs.append(MessageRecord(99, "100", "b", "", "assistant", "我是回复", t0 + 180))
    digest = build_hourly_digest(
        recs, bot_name="Spectra", tz=TZ, samples_per_hour=2, max_chars=500
    )
    lines = digest.splitlines()
    assert len(lines) == 3
    assert "[20:00 群友0]: 消息0" in lines[0]
    assert "[20:03 Spectra(你)]: 我是回复" in lines[1]
    assert "[20:05 群友5]: 消息5" in lines[2]
    short = build_hourly_digest(
        recs, bot_name="Spectra", tz=TZ, samples_per_hour=6, max_chars=20
    )
    assert len(short) <= 20 and short.endswith("…")


@pytest.mark.asyncio
async def test_jev_evaluate_diary_worth_protocols_and_degradation() -> None:
    unconf = JevClient(JevConfig(api_key="", base_url=""))
    res_none = await unconf.evaluate_diary_worth(
        [{"d": "hi"}], instructions="{index}", true_desc="y", false_desc="n"
    )
    assert res_none is None

    s1_ans = {"answers": {"s0": {"noul": 0.82}, "s1": {"noul": 0.15}}}
    s1_tr = httpx.MockTransport(lambda _: httpx.Response(200, json=s1_ans))
    s1_cfg = JevConfig(
        api_key="k",
        base_url="https://api.systemone.ai/v1/decisions",
        protocol="system_one",
    )
    async with httpx.AsyncClient(transport=s1_tr) as hc:
        scores = await JevClient(s1_cfg, http_client=hc).evaluate_diary_worth(
            [{"session_key": "g1"}, {"session_key": "p2"}],
            instructions="判断 {index}",
            true_desc="是",
            false_desc="否",
        )
    assert scores == {0: pytest.approx(0.82), 1: pytest.approx(0.15)}

    oa_ans = {"answers": [{"name": "s0", "type": "predicate", "probability": 0.77}]}
    oa_tr = httpx.MockTransport(lambda _: httpx.Response(200, json=oa_ans))
    oa_cfg = JevConfig(
        api_key="k",
        base_url="https://openrouter.ai/api/alpha/decisions",
        protocol="openai_decision",
    )
    async with httpx.AsyncClient(transport=oa_tr) as hc:
        scores_oa = await JevClient(oa_cfg, http_client=hc).evaluate_diary_worth(
            [{"session_key": "g1"}],
            instructions="判断 {index}",
            true_desc="是",
            false_desc="否",
        )
    assert scores_oa == {0: pytest.approx(0.77)}


@pytest.mark.asyncio
async def test_diary_pipeline_weights_callback_and_privacy(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.access.owner_qq = "88888"
    cfg.diary.min_user_messages = 3
    cfg.diary.jev_worth_threshold = 0.50

    async with Database(cfg.db.path) as db:
        ms = MessageStore(db)
        ps = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        mem = MemoryStore(db, cfg.memory)
        await ms.init()
        await ps.init()
        await mem.init()
        await mem.patch_user_profile("88888", private_notes="主人最近在准备发布会")

        await _msg(ms, None, "88888", "主人", "发布会终于过了", _ts(2026, 5, 9, 23, 30))
        await _msg(
            ms, None, "88888", "Bot", "辛苦啦", _ts(2026, 5, 9, 23, 31), "assistant"
        )
        for i in range(3):
            await _msg(
                ms, "10001", f"20{i}", f"友{i}", f"新番{i}", _ts(2026, 5, 10, 2, i)
            )
            await _msg(ms, "99999", "3001", "刷屏", "签到", _ts(2026, 5, 9, 12, i))

        class _StubJev:
            async def evaluate_diary_worth(
                self, sessions: Any, **kw: Any
            ) -> dict[int, float]:
                m = {"private:88888": 0.20, "group:10001": 0.70}
                return {
                    i: m.get(s["session_key"], 0.10) for i, s in enumerate(sessions)
                }

        sub1 = (
            '```json\n{"mood":"心疼","summary":"主人发布会顺利通过","highlights":["发布会"],'
            '"unspoken_thought":"抱抱","owner_watch_item":"早睡"}\n```'
        )
        sub2 = (
            '{"mood":"热闹","summary":"凌晨聊新番","highlights":["新番"],'
            '"unspoken_thought":"熬夜","owner_watch_item":""}'
        )
        sup_obj = {
            "title": "星夜与新番",
            "mood": "温暖",
            "tier": "heart",
            "public_diary": "深夜在群里聊了新番，很开心的一天。",
            "private_diary": "偷偷记下主人发布会大成功，替他骄傲！",
            "owner_brief": "早安主人！昨天发布会辛苦啦~",
        }
        llm = _FakeLLM([sub1, sub2, json.dumps(sup_obj, ensure_ascii=False)])
        created: list[DailyDiaryRecord] = []

        async def _on_created(rec: DailyDiaryRecord) -> None:
            created.append(rec)

        store = DiaryStore(db, cfg, wall_clock_fn=lambda: float(_ts(2026, 5, 9, 10, 0)))
        await store.init()
        mgr = DiaryManager(
            db,
            cfg,
            diary_store=store,
            message_store=ms,
            persona_store=ps,
            llm_client=llm,  # type: ignore[arg-type]
            memory_store=mem,
            jev_client=_StubJev(),  # type: ignore[arg-type]
            on_daily_diary_created=_on_created,
            wall_clock_fn=lambda: float(_ts(2026, 5, 10, 4, 5)),
        )

        daily = await mgr.generate_for_date("2026-05-09")
        assert (
            daily is not None and daily.title == "星夜与新番" and daily.tier == "heart"
        )
        assert daily.session_count == 2 and len(created) == 1

        by_key = {
            s.session_key: s for s in await store.get_session_diaries("2026-05-09")
        }
        assert set(by_key) == {"private:88888", "group:10001"}
        assert by_key["private:88888"].weight > by_key["group:10001"].weight

        sup_prompt = llm.calls[-1][1]["content"]
        assert (
            "[私密单聊-严禁写入公开日记]" in sup_prompt and "[公开群聊]" in sup_prompt
        )
        assert await mgr.generate_for_date("2026-05-08") is None

        g_tool = build_read_diary_tool(store, group_id="10001", is_owner=False)
        g_res = json.loads(await g_tool.handler(date="2026-05-09"))
        assert "public_diary" in g_res and "private_diary" not in g_res
        assert "发布会" not in json.dumps(g_res, ensure_ascii=False)
        dm_tool = build_read_diary_tool(store, group_id=None, is_owner=False)
        assert "private_diary" not in json.loads(
            await dm_tool.handler(date="2026-05-09")
        )
        ow_tool = build_read_diary_tool(store, group_id=None, is_owner=True)
        ow_res = json.loads(await ow_tool.handler(date="2026-05-09"))
        assert (
            "发布会大成功" in ow_res["private_diary"]
            and "新番" in ow_res["public_diary"]
        )
        listing = json.loads(await g_tool.handler(date=""))["recent_diaries"]
        assert [d["diary_date"] for d in listing] == ["2026-05-09"]


@pytest.mark.asyncio
async def test_fuzzy_impression_forgetting_curve_and_privacy(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    async with Database(cfg.db.path) as db:
        store = DiaryStore(db, cfg)
        await store.init()
        rows = [
            (
                "2026-05-19",
                "昨天的晴天",
                "开心",
                "normal",
                "昨天阳光很好",
                "秘密心事XYZ",
            ),
            ("2026-05-15", "五天普通", "平静", "normal", "普通五天正文不展开", "秘5"),
            ("2026-05-14", "五天重要", "激动", "important", "五天重要片段保留正文", ""),
            ("2026-05-10", "十天普通", "平静", "normal", "十天普通应遗忘", ""),
            ("2026-05-09", "十天心动", "心动", "heart", "十天心动正文不展开", ""),
        ]
        for d, title, mood, tier, pub, priv in rows:
            await store.upsert_daily_diary(
                diary_date=d,
                title=title,
                mood=mood,
                tier=tier,  # type: ignore[arg-type]
                public_diary=pub,
                private_diary=priv,
                owner_brief="",
                session_count=1,
            )

        gb = await store.render_fuzzy_impression(
            group_id="100", is_owner=False, today_date="2026-05-20"
        )
        assert (
            "【我这几天的日记印象】" in gb
            and "昨天阳光很好" in gb
            and "秘密心事XYZ" not in gb
        )
        assert "五天普通" in gb and "普通五天正文不展开" not in gb
        assert "五天重要片段保留正文" in gb and "十天普通" not in gb
        assert "十天心动" in gb and "十天心动正文不展开" not in gb
        ob = await store.render_fuzzy_impression(
            group_id=None, is_owner=True, today_date="2026-05-20"
        )
        assert "秘密心事XYZ" in ob


@pytest.mark.asyncio
async def test_catchup_guard_0830_brief_and_bot_wiring(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.access.owner_qq = "88888"
    cfg.diary.catchup_days = 3
    cfg.web_search.enabled = False
    cfg.stickers.enabled = False
    cfg.memory.enabled = False

    async with Database(cfg.db.path) as db:
        ms = MessageStore(db)
        ps = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await ms.init()
        await ps.init()
        store = DiaryStore(
            db, cfg, wall_clock_fn=lambda: float(_ts(2026, 5, 10, 10, 0))
        )
        await store.init()
        assert await store.get_started_date() == "2026-05-10"

        await _msg(ms, None, "88888", "主人", "部署前消息", _ts(2026, 5, 9, 20, 0))
        await _msg(ms, None, "88888", "主人", "部署后消息", _ts(2026, 5, 10, 20, 0))

        sub = (
            '{"mood":"开心","summary":"第一天","highlights":[],'
            '"unspoken_thought":"","owner_watch_item":""}'
        )
        sup = json.dumps(
            {
                "title": "第一天",
                "mood": "开心",
                "tier": "normal",
                "public_diary": "公开记忆片段",
                "private_diary": "绝对私密片段",
                "owner_brief": "早安主人，这是昨日简报！",
            },
            ensure_ascii=False,
        )
        adapter = _FakeAdapter()
        mgr = DiaryManager(
            db,
            cfg,
            diary_store=store,
            message_store=ms,
            persona_store=ps,
            llm_client=_FakeLLM([sub, sup]),  # type: ignore[arg-type]
            adapter=adapter,  # type: ignore[arg-type]
        )

        gen = await mgr.run_once(now_ts=_ts(2026, 5, 11, 8, 29))
        assert [g.diary_date for g in gen] == ["2026-05-10"]
        assert await store.get_daily_diary("2026-05-09") is None and adapter.sent == []

        await mgr.run_once(now_ts=_ts(2026, 5, 11, 8, 30))
        assert (
            len(adapter.sent) == 1
            and adapter.sent[0]["text"] == "早安主人，这是昨日简报！"
        )
        await mgr.run_once(now_ts=_ts(2026, 5, 11, 8, 35))
        assert len(adapter.sent) == 1

    fake_llm = _FakeLLM([])
    async with SpectraBot(
        cfg,
        llm_client=fake_llm,  # type: ignore[arg-type]
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(_ts(2026, 5, 11, 12, 0)),
    ) as bot:
        assert bot.diary_store is not None and bot.message_store is not None
        t_in = _ts(2026, 5, 11, 12, 5)
        mid = await _msg(
            bot.message_store, "100", "20001", "路人", "昨天干嘛了？", t_in
        )
        in_msg = InboundMessage(
            mid, "m1", "999", "100", "20001", "路人", "昨天干嘛了？", True, False, t_in
        )
        dec = GateDecision(
            "group:100",
            "100",
            "20001",
            "999",
            "m1",
            (in_msg,),
            True,
            True,
            False,
            "default",
            "mentioned",
        )
        await bot._handle_trigger(dec)
        call = fake_llm.tool_loop_calls[0]
        sys_p = call["messages"][0]["content"]
        assert "公开记忆片段" in sys_p and "绝对私密片段" not in sys_p
        assert "read_diary" in [t.name for t in call["tools"]]
