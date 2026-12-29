"""Regression tests for PR #67: per-group hourly cap overrides, unanswered backoff,
two-layer engagement reset, dry-run safety, zero-new-table startup hydration,
Director group_rhythm rate snapshot, hot-reload, and WebUI trace labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    HOT_RELOAD_FIELDS_BY_SECTION,
    HOT_RELOAD_GATE_FIELDS,
    AppConfig,
    GateConfig,
    config_change_requires_restart,
)
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult, ReplyBrief
from spectra.gate import EntryGate
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, InboundPokeEvent, UnmuteAnchor


class _FakeClock:
    def __init__(self, start: float = 10_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeLLM:
    def __init__(self, reply: str = "好呀，我来看看") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def run_tool_loop(self, msgs: list[dict[str, Any]], **_: Any) -> AgentResult:
        self.calls.append([dict(m) for m in msgs])
        return AgentResult(
            content=self.reply,
            messages=[*msgs, {"role": "assistant", "content": self.reply}],
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=20, output=10),
        )

    async def close(self) -> None:
        return None


class _FakeDir:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []
        self.is_configured = True

    def set_usage_callback(self, cb: Any) -> None:
        return None

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(kw)
        return self._fn(kw)

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self, *, dry_run_groups: set[str] | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.pokes: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None
        self._ts = 1_700_000_000
        self._unmute_anchors: dict[str, UnmuteAnchor] = {}
        self._dry_run_groups = set(dry_run_groups or ())

    def is_dry_run(self, group_id: str | None = None) -> bool:
        return group_id is not None and group_id in self._dry_run_groups

    def consume_unmute_anchor(self, group_id: str) -> UnmuteAnchor | None:
        return self._unmute_anchors.pop(group_id, None)

    def get_cached_member_name(self, group_id: str | None, user_id: str) -> str | None:
        return f"User{user_id}"

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append({"text": text, "group_id": group_id, **kw})
        self._ts += 1
        assert self._ms is not None
        uid = kw.get("self_id", "bot1") if group_id is not None else user_id
        return await self._ms.append_message(
            group_id=group_id,
            user_id=uid,
            sender_name="小鲸鱼",
            role="assistant",
            content=text,
            created_at=self._ts,
        )

    async def send_poke(
        self,
        *,
        user_id: str,
        group_id: str | None = None,
        self_id: str | None = None,
    ) -> bool:
        self.pokes.append({"user_id": user_id, "group_id": group_id})
        return True

    async def shutdown(self) -> None:
        return None


def _msg(
    db_id: int,
    group_id: str,
    user_id: str = "u1",
    content: str = "大家好",
    *,
    mentioned: bool = False,
    ts: int = 1_700_000_100,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=f"m{db_id}",
        self_id="bot1",
        group_id=group_id,
        user_id=user_id,
        sender_name=f"User{user_id}",
        content=content,
        is_mentioned_bot=mentioned,
        starts_with_at_other=False,
        timestamp=ts,
    )


def _dir_reply(
    target_id: int,
    *,
    addressee: str = "open_to_group",
    action: str = "reply",
    degraded: bool = False,
) -> DirectorResult:
    return DirectorResult(
        message_updates=(),
        decision=DirectorDecision(
            addressee=addressee,  # type: ignore[arg-type]
            action=action,  # type: ignore[arg-type]
            target_msg_id=target_id,
            should_quote=False,
            effort="low",
            reason="有具体内容可聊",
            reply_brief=ReplyBrief(intent="engage", direction="自然接话"),
        ),
        degraded=degraded,
    )


def test_gate_config_validation_and_hot_reload_allowlist() -> None:
    cfg = GateConfig(
        proactive_max_per_hour=10,
        group_hourly_cap_overrides={" 10001 ": 0, "10002": 25},
        unanswered_backoff_threshold=3,
        unanswered_backoff_minutes=15,
    )
    assert cfg.group_hourly_cap_overrides == {"10001": 0, "10002": 25}
    assert cfg.unanswered_backoff_threshold == 3
    assert cfg.unanswered_backoff_minutes == 15

    with pytest.raises(ValidationError):
        GateConfig(group_hourly_cap_overrides={"10001": -1})
    with pytest.raises(ValidationError):
        GateConfig(group_hourly_cap_overrides={"  ": 5})
    with pytest.raises(ValidationError):
        GateConfig(group_hourly_cap_overrides={"10001": True})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        GateConfig(unanswered_backoff_threshold=-1)
    with pytest.raises(ValidationError):
        GateConfig(unanswered_backoff_threshold=11)
    with pytest.raises(ValidationError):
        GateConfig(unanswered_backoff_minutes=0)
    with pytest.raises(ValidationError):
        GateConfig(unanswered_backoff_minutes=241)

    assert "gate" in HOT_RELOAD_FIELDS_BY_SECTION
    assert {
        "group_hourly_cap_overrides",
        "unanswered_backoff_threshold",
        "unanswered_backoff_minutes",
    }.issubset(HOT_RELOAD_GATE_FIELDS)

    before = AppConfig()
    after = AppConfig(
        gate={
            "proactive_max_per_hour": 8,
            "group_hourly_cap_overrides": {"g_silent": 0, "g_busy": 30},
            "unanswered_backoff_threshold": 3,
            "unanswered_backoff_minutes": 10,
        }
    )
    assert config_change_requires_restart(before, after) is False
    assert "in_unanswered_backoff" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "group_rhythm" in DEFAULT_DIRECTOR_SYSTEM_PROMPT


async def test_per_group_hourly_cap_overrides_and_silent_group(tmp_path: Path) -> None:
    clock = _FakeClock()
    async with Database(tmp_path / "bot.db") as db:
        store = MessageStore(db)
        await store.init()
        cfg = AppConfig(
            gate={
                "proactive_max_per_hour": 2,
                "proactive_cooldown_sec": 0.0,
                "group_hourly_cap_overrides": {
                    "g_high": 4,
                    "g_low": 1,
                    "g_silent": 0,
                },
                "unanswered_backoff_threshold": 0,
                "density_limit_enabled": False,
            }
        )
        async with EntryGate(cfg, store, clock_fn=clock, sleep_fn=clock.sleep) as gate:
            # Silent group (override=0): proactive blocked with filtered_group_silent,
            # direct mention still allowed.
            assert (
                gate.check_director_guardrails(
                    "g_silent",
                    (_msg(1, "g_silent", content="有人吗"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                == "filtered_group_silent"
            )
            assert (
                gate.check_director_guardrails(
                    "g_silent",
                    (_msg(2, "g_silent", content="@小鲸鱼 帮我看看", mentioned=True),),
                    batch_mentioned=True,
                    target_user_id="u1",
                    affinity=None,
                )
                is None
            )

            # Lower-than-global override (1 < global 2)
            assert (
                gate.check_director_guardrails(
                    "g_low",
                    (_msg(3, "g_low"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                is None
            )
            gate.record_group_reply("g_low", proactive=True)
            assert (
                gate.check_director_guardrails(
                    "g_low",
                    (_msg(4, "g_low"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                == "filtered_hourly_cap"
            )

            # Higher-than-global override (4 > global 2)
            for _ in range(3):
                gate.record_group_reply("g_high", proactive=True)
            assert (
                gate.check_director_guardrails(
                    "g_high",
                    (_msg(5, "g_high"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                is None
            )
            gate.record_group_reply("g_high", proactive=True)
            assert (
                gate.check_director_guardrails(
                    "g_high",
                    (_msg(6, "g_high"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                == "filtered_hourly_cap"
            )


async def test_unanswered_backoff_dry_run_safety_and_expiry(tmp_path: Path) -> None:
    clock = _FakeClock()
    async with Database(tmp_path / "bot.db") as db:
        store = MessageStore(db)
        await store.init()
        cfg = AppConfig(
            gate={
                "proactive_max_per_hour": 10,
                "proactive_cooldown_sec": 0.0,
                "unanswered_backoff_threshold": 2,
                "unanswered_backoff_minutes": 20,
                "density_limit_enabled": False,
            }
        )
        async with EntryGate(cfg, store, clock_fn=clock, sleep_fn=clock.sleep) as gate:
            # Dry-run proactive replies count toward hourly quota, not backoff.
            gate.record_group_reply("g_dry", proactive=True, dry_run=True)
            gate.record_group_reply("g_dry", proactive=True, dry_run=True)
            gate.record_group_reply("g_dry", proactive=True, dry_run=True)
            snap_dry = gate.get_group_rate_snapshot("g_dry")
            assert snap_dry["hourly_used"] == 3
            assert snap_dry["hourly_remaining"] == 7
            assert snap_dry["in_unanswered_backoff"] is False
            assert "backoff_remaining_sec" not in snap_dry
            assert (
                gate.check_director_guardrails(
                    "g_dry",
                    (_msg(1, "g_dry"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                is None
            )

            # Real proactive replies trigger 20-minute backoff after 2 unanswered turns.
            gate.record_group_reply("g_real", proactive=True, dry_run=False)
            assert (
                gate.get_group_rate_snapshot("g_real")["in_unanswered_backoff"] is False
            )
            gate.record_group_reply("g_real", proactive=True, dry_run=False)
            snap = gate.get_group_rate_snapshot("g_real")
            assert snap["in_unanswered_backoff"] is True
            assert snap["backoff_remaining_sec"] == 1200
            assert (
                gate.check_director_guardrails(
                    "g_real",
                    (_msg(2, "g_real"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                == "filtered_unanswered_backoff"
            )
            # Direct mention bypasses backoff.
            assert (
                gate.check_director_guardrails(
                    "g_real",
                    (_msg(3, "g_real", mentioned=True),),
                    batch_mentioned=True,
                    target_user_id="u1",
                    affinity=None,
                )
                is None
            )

            # After 20 minutes, backoff expires automatically.
            clock.now += 1200.0
            snap_after = gate.get_group_rate_snapshot("g_real")
            assert snap_after["in_unanswered_backoff"] is False
            assert "backoff_remaining_sec" not in snap_after
            assert (
                gate.check_director_guardrails(
                    "g_real",
                    (_msg(4, "g_real"),),
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                )
                is None
            )


async def test_two_layer_engagement_reset_and_director_rhythm_and_hot_reload(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    wall_ts = [1_700_000_500.0]
    addressee_box = ["open_to_group"]
    degraded_box = [False]

    def _dir_fn(kw: dict[str, Any]) -> DirectorResult:
        pending = kw["pending_messages"]
        target_id = int(pending[-1]["id"])
        return _dir_reply(
            target_id,
            addressee=addressee_box[0],
            action="reply",
            degraded=degraded_box[0],
        )

    fake_dir = _FakeDir(_dir_fn)
    fake_llm = _FakeLLM("收到啦")
    adapter = _FakeAdapter()

    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        napcat={"dry_run": False},
        gate={
            "proactive_max_per_hour": 10,
            "proactive_cooldown_sec": 0.0,
            "unanswered_backoff_threshold": 2,
            "unanswered_backoff_minutes": 20,
            "density_limit_enabled": False,
        },
        poke={"enabled": True},
        sleep={"enabled": False},
        director={"natural_batch_debounce_sec": 0.0},
    )

    async with SpectraBot(
        cfg,
        llm_client=fake_llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        director_client=fake_dir,  # type: ignore[arg-type]
        clock_fn=clock,
        sleep_fn=clock.sleep,
        wall_clock_fn=lambda: wall_ts[0],
    ) as bot:
        assert bot.gate is not None
        assert bot.message_store is not None
        adapter._ms = bot.message_store

        # Put g1 into unanswered backoff.
        bot.gate.record_group_reply("g1", proactive=True, dry_run=False)
        bot.gate.record_group_reply("g1", proactive=True, dry_run=False)
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True

        # 1. open_to_group does NOT clear backoff; group_rhythm carries snapshot.
        db_id_1 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="今天天气不错",
            created_at=int(wall_ts[0]),
        )
        addressee_box[0] = "open_to_group"
        await bot._process_director_batch_body(
            "g1", (_msg(db_id_1, "g1", "u1", "今天天气不错"),), trace_id="t1"
        )
        assert len(adapter.sent) == 0
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True
        rhythm_sent = fake_dir.calls[-1]["group_rhythm"]
        assert "hourly_used" not in rhythm_sent
        assert "hourly_limit" not in rhythm_sent
        assert rhythm_sent["hourly_remaining"] == 8
        assert rhythm_sent["in_unanswered_backoff"] is True
        assert rhythm_sent["backoff_remaining_sec"] > 0

        # 2. pair_private also does NOT clear backoff.
        db_id_2 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="你代码跑通了吗",
            created_at=int(wall_ts[0]) + 1,
        )
        addressee_box[0] = "pair_private"
        await bot._process_director_batch_body(
            "g1", (_msg(db_id_2, "g1", "u2", "你代码跑通了吗"),), trace_id="t2"
        )
        assert len(adapter.sent) == 0
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True

        # 3a. Semantic to_self WITHOUT valid continuation anchor does NOT break ice.
        db_id_3a = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="小鲸鱼刚才说得对",
            created_at=int(wall_ts[0]) + 2,
        )
        addressee_box[0] = "to_self"
        await bot._process_director_batch_body(
            "g1", (_msg(db_id_3a, "g1", "u1", "小鲸鱼刚才说得对"),), trace_id="t3a"
        )
        assert len(adapter.sent) == 0
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True

        # 3b. Code-verified continuation (recent bot reply to u1) breaks ice.
        bot_anchor_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="小鲸鱼",
            role="assistant",
            content="前面那句",
            created_at=int(wall_ts[0]) + 3,
        )
        bot.gate.record_group_reply(
            "g1",
            reply_kind="initiation",
            target_user_id="u1",
            reply_db_id=bot_anchor_id,
            dry_run=False,
        )
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True
        db_id_3 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="对呀就是这个",
            created_at=int(wall_ts[0]) + 4,
        )
        addressee_box[0] = "to_self"
        await bot._process_director_batch_body(
            "g1", (_msg(db_id_3, "g1", "u1", "对呀就是这个"),), trace_id="t3"
        )
        assert len(adapter.sent) == 1
        # Continuation cleared streak (0) and does not increment it.
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is False

        # Trigger backoff again (2 unanswered initiations), then break ice via poke.
        bot.gate.record_group_reply("g1", proactive=True, dry_run=False)
        bot.gate.record_group_reply("g1", proactive=True, dry_run=False)
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True
        await bot._handle_poke(
            InboundPokeEvent(
                self_id="bot1",
                user_id="u1",
                target_id="bot1",
                group_id="g1",
                timestamp=int(wall_ts[0]) + 5,
            )
        )
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is False

        # Trigger backoff again, then break ice via @mention in _handle_inbound_message.
        bot.gate.record_group_reply("g1", proactive=True, dry_run=False)
        bot.gate.record_group_reply("g1", proactive=True, dry_run=False)
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is True
        db_id_4 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="@小鲸鱼 在吗",
            created_at=int(wall_ts[0]) + 10,
        )
        await bot._handle_inbound_message(
            _msg(db_id_4, "g1", "u1", "@小鲸鱼 在吗", mentioned=True)
        )
        assert bot.gate.get_group_rate_snapshot("g1")["in_unanswered_backoff"] is False

        # 4. Hot-reload per-group cap override to 0 immediately takes effect.
        new_cfg = cfg.model_copy(deep=True)
        new_cfg.gate.group_hourly_cap_overrides = {"g1": 0}
        await bot.apply_hot_config(new_cfg)
        assert bot.gate.get_group_rate_snapshot("g1")["hourly_limit"] == 0
        assert (
            bot.gate.check_director_guardrails(
                "g1",
                (_msg(db_id_4 + 1, "g1", "u1", "有人吗"),),
                batch_mentioned=False,
                target_user_id="u1",
                affinity=None,
            )
            == "filtered_group_silent"
        )


async def test_startup_hydration_zero_new_tables_and_graceful_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "bot.db"
    wall_now = 1_700_010_000.0

    # Pre-populate messages table before bot startup (simulating restart).
    async with Database(db_path) as db:
        store = MessageStore(db)
        await store.init()
        # 2 recent assistant messages in g1 (within 1 hour)
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="小鲸鱼",
            role="assistant",
            content="最近回复1",
            created_at=int(wall_now - 300),
        )
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="小鲸鱼",
            role="assistant",
            content="最近回复2",
            created_at=int(wall_now - 60),
        )
        # 1 stale assistant message in g1 (> 1 hour ago) -> must be excluded
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="小鲸鱼",
            role="assistant",
            content="旧回复",
            created_at=int(wall_now - 4000),
        )
        # 1 user message in g1 -> must be excluded
        await store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="人类消息",
            created_at=int(wall_now - 30),
        )
        # 1 private assistant message -> must be excluded
        await store.append_message(
            group_id=None,
            user_id="u1",
            sender_name="小鲸鱼",
            role="assistant",
            content="私聊回复",
            created_at=int(wall_now - 20),
        )

        # Direct query verification
        recent = await store.get_recent_assistant_timestamps_by_group(
            int(wall_now - 3600)
        )
        assert recent == {"g1": [wall_now - 300, wall_now - 60]}

    # Start SpectraBot with a distinct monotonic clock to verify monotonic mapping!
    mono_clock = _FakeClock(start=500.0)
    cfg = AppConfig(
        db={"path": db_path},
        gate={
            "proactive_max_per_hour": 2,
            "unanswered_backoff_threshold": 2,
            "density_limit_enabled": False,
        },
    )
    async with SpectraBot(
        cfg,
        llm_client=_FakeLLM(),  # type: ignore[arg-type]
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        director_client=_FakeDir(lambda kw: _dir_reply(1)),  # type: ignore[arg-type]
        clock_fn=mono_clock,
        sleep_fn=mono_clock.sleep,
        wall_clock_fn=lambda: wall_now,
    ) as bot:
        assert bot.gate is not None
        snap = bot.gate.get_group_rate_snapshot("g1")
        assert snap["hourly_used"] == 2
        assert snap["hourly_remaining"] == 0
        assert snap["in_unanswered_backoff"] is False
        assert (
            bot.gate.check_director_guardrails(
                "g1",
                (_msg(99, "g1"),),
                batch_mentioned=False,
                target_user_id="u1",
                affinity=None,
            )
            == "filtered_hourly_cap"
        )
        # Advance monotonic clock by 3350s: -300s reply expires, -60s remains.
        mono_clock.now += 3350.0
        snap_later = bot.gate.get_group_rate_snapshot("g1")
        assert snap_later["hourly_used"] == 1
        assert snap_later["hourly_remaining"] == 1

    # Verify startup does not fail when hydration query raises.
    async def _boom(self: MessageStore, since_ts: int) -> dict[str, list[float]]:
        raise RuntimeError("transient db glitch")

    monkeypatch.setattr(MessageStore, "get_recent_assistant_timestamps_by_group", _boom)
    async with SpectraBot(
        cfg,
        llm_client=_FakeLLM(),  # type: ignore[arg-type]
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        director_client=_FakeDir(lambda kw: _dir_reply(1)),  # type: ignore[arg-type]
        clock_fn=_FakeClock(start=100.0),
        wall_clock_fn=lambda: wall_now,
    ) as bot_fallback:
        assert bot_fallback.gate is not None
        assert bot_fallback.gate.get_group_rate_snapshot("g1")["hourly_used"] == 0


def test_webui_trace_labels_and_csp_invariants() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    js_text = (repo_root / "spectra" / "static" / "webui.js").read_text(
        encoding="utf-8"
    )
    assert 'filtered_unanswered_backoff: "连续无人理退避中"' in js_text
    assert 'filtered_group_silent: "该群已设静默仅回@"' in js_text
    assert "innerHTML" not in js_text
    assert "res.json(" not in js_text
