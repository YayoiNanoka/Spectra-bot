"""Tests for PR #106: Usage Analytics v2 (director fix, persona/agent, WebUI)."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import AppConfig, DirectorConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.director import DirectorClient
from spectra.model_transport import (
    get_current_persona_id,
    get_current_session_key,
    model_call_scope,
)
from spectra.personas import PersonaStore
from spectra.usage import (
    _MIGRATIONS,
    GLOBAL_USAGE_SCENES,
    USAGE_AGENTS,
    UsageRecord,
    UsageStore,
    is_global_usage_scene,
    resolve_usage_agent,
)
from spectra.webui import create_webui_app


async def test_sqlite_v1_to_v2_migration_preserves_history_and_is_idempotent() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now_ts = datetime(2026, 7, 1, 14, 30, tzinfo=tz).timestamp()
    hb = (int(datetime(2026, 7, 1, 10, 0, tzinfo=tz).timestamp()) // 3600) * 3600

    async with Database(":memory:") as db:
        # Simulate a legacy v1 database with existing rows
        await db.migrate("model_usage_hourly", _MIGRATIONS[:1])
        await db.execute(
            """
            INSERT INTO model_usage_hourly (
                hour_bucket, kind, scene, model,
                request_count, error_count, local_cache_hits,
                input_tokens, cached_tokens, output_tokens, reasoning_tokens,
                total_latency_ms, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (hb, "llm", "chat_reply", "gpt-5", 3, 1, 0, 1200, 600, 300, 40, 1500.0, hb),
        )
        await db.execute(
            """
            INSERT INTO model_usage_hourly (
                hour_bucket, kind, scene, model,
                request_count, error_count, local_cache_hits,
                input_tokens, cached_tokens, output_tokens, reasoning_tokens,
                total_latency_ms, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (hb, "jev", "director", "dir-v1", 2, 0, 0, 800, 400, 100, 0, 600.0, hb),
        )

        # Upgrade to v2 and run init() twice to verify idempotency
        store = UsageStore(db)
        await store.init()
        await store.init()

        rows = await db.fetchall(
            "SELECT kind, scene, model, persona_id, request_count, input_tokens "
            "FROM model_usage_hourly ORDER BY kind, scene"
        )
        assert len(rows) == 2
        assert all(str(r["persona_id"]) == "" for r in rows)

        # New writes with persona_id coexist in the same hour_bucket without colliding
        await store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=500,
                cached_tokens=350,
                output_tokens=100,
                latency_ms=400.0,
                timestamp=hb + 120,
                persona_id="persona_alpha",
            )
        )

        summary = await store.query_summary(
            window="today", tz_name="Asia/Shanghai", now=now_ts
        )
        assert summary["totals"]["request_count"] == 6
        assert summary["totals"]["input_tokens"] == 2500

        global_only = await store.query_summary(
            window="today", persona="__global__", tz_name="Asia/Shanghai", now=now_ts
        )
        assert global_only["totals"]["request_count"] == 5
        assert global_only["totals"]["input_tokens"] == 2000

        alpha_only = await store.query_summary(
            window="today", persona="persona_alpha", tz_name="Asia/Shanghai", now=now_ts
        )
        assert alpha_only["totals"]["request_count"] == 1
        assert alpha_only["totals"]["input_tokens"] == 500


async def test_director_legacy_jev_and_new_director_unified_normalization() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now_ts = datetime(2026, 7, 1, 15, 0, tzinfo=tz).timestamp()
    t1 = datetime(2026, 7, 1, 12, 0, tzinfo=tz).timestamp()

    # Verify DirectorClient emits kind="director" on both success and failure
    recorded: list[UsageRecord] = []
    responses = [
        httpx.Response(
            200,
            json={
                "model": "dir-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "message_updates": [],
                                    "decision": {
                                        "addressee": "open_to_group",
                                        "reason": "quiet",
                                        "action": "ignore",
                                    },
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 200},
                },
            },
        ),
        httpx.Response(500, text="server error"),
    ]

    def _handler(_req: httpx.Request) -> httpx.Response:
        return (
            responses.pop(0) if responses else httpx.Response(500, text="server error")
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        client = DirectorClient(
            DirectorConfig(
                enabled=True,
                base_url="https://example.test/v1",
                api_key="sk-test",
                model="dir-model",
            ),
            http_client=http,
            retry_wait=wait_none(),
            usage_callback=recorded.append,
        )
        ok_res = await client.evaluate(pending_messages=[{"id": 1, "content": "hi"}])
        fail_res = await client.evaluate(pending_messages=[{"id": 2, "content": "yo"}])

    assert not ok_res.degraded and fail_res.degraded
    assert [(r.kind, r.scene, r.ok) for r in recorded] == [
        ("director", "director", True),
        ("director", "director", False),
    ]

    # Verify UsageStore merges legacy (jev/director) with new kind="director"
    async with Database(":memory:") as db:
        store = UsageStore(db)
        await store.init()
        await store.record(
            UsageRecord(
                kind="jev",
                scene="director",
                model="dir-legacy",
                input_tokens=400,
                cached_tokens=300,
                output_tokens=50,
                latency_ms=200.0,
                timestamp=t1,
            )
        )
        await store.record(
            UsageRecord(
                kind="director",
                scene="director",
                model="dir-v2",
                input_tokens=600,
                cached_tokens=500,
                output_tokens=80,
                latency_ms=300.0,
                timestamp=t1,
                persona_id="persona_alpha",
            )
        )
        await store.record(
            UsageRecord(
                kind="jev",
                scene="jev_gate",
                model="jev-mini",
                input_tokens=100,
                output_tokens=10,
                latency_ms=50.0,
                timestamp=t1,
                persona_id="persona_alpha",
            )
        )

        dir_only = await store.query_summary(
            window="today", kind="director", tz_name="Asia/Shanghai", now=now_ts
        )
        assert dir_only["totals"]["request_count"] == 2
        assert dir_only["totals"]["input_tokens"] == 1000
        assert dir_only["totals"]["cached_tokens"] == 800
        assert [a["agent"] for a in dir_only["by_agent"]] == ["director"]

        jev_only = await store.query_summary(
            window="today", kind="jev", tz_name="Asia/Shanghai", now=now_ts
        )
        assert jev_only["totals"]["request_count"] == 1
        assert [s["scene"] for s in jev_only["by_scene"]] == ["jev_gate"]


def test_resolve_usage_agent_all_eight_agents_and_global_scenes() -> None:
    expected_cases = [
        ("chat_reply", "llm", "speaker"),
        ("proactive", "llm", "speaker"),
        ("bedtime_goodnight", "llm", "speaker"),
        ("owner_notify", "llm", "speaker"),
        ("llm_compaction", "llm", "speaker"),
        ("unmapped_llm_scene", "llm", "speaker"),
        ("director", "jev", "director"),
        ("director", "director", "director"),
        ("vision_inbound", "vision", "vision"),
        ("vision_sticker", "vision", "vision"),
        ("vision", "vision", "vision"),
        ("other_vision", "vision", "vision"),
        ("memory_extract", "llm", "memory"),
        ("consolidate_topic", "llm", "memory"),
        ("profile_observe", "llm", "profile"),
        ("profile_synthesis", "llm", "profile"),
        ("profile_compress", "llm", "profile"),
        ("diary_session", "llm", "diary"),
        ("diary_summary", "llm", "diary"),
        ("signature", "llm", "diary"),
        ("diary", "llm", "diary"),
        ("jev_gate", "jev", "jev"),
        ("jev_continuity", "jev", "jev"),
        ("jev_rerank", "jev", "jev"),
        ("jev_sticker", "jev", "jev"),
        ("jev_diary", "jev", "jev"),
        ("jev_still_fits", "jev", "jev"),
        ("jev_post_draft", "jev", "jev"),
        ("jev_custom", "jev", "jev"),
        ("embedding_memory", "embedding", "embedding_kb"),
        ("embedding_sticker", "embedding", "embedding_kb"),
        ("embedding_reembed", "embedding", "embedding_kb"),
        ("embedding_sticker_reembed", "embedding", "embedding_kb"),
        ("embedding_kb", "embedding", "embedding_kb"),
        ("embedding", "embedding", "embedding_kb"),
        ("character_detective", "llm", "embedding_kb"),
        ("detective_extract", "llm", "embedding_kb"),
        ("detective_verify", "llm", "embedding_kb"),
        ("kb_web_distill", "llm", "embedding_kb"),
        ("vision_custom_probe", "llm", "vision"),
        ("other_emb", "embedding", "embedding_kb"),
        ("sticker_agent", "llm", "sticker_agent"),
        ("sticker_agent_vision", "vision", "sticker_agent"),
        ("sticker_ai_edit", "llm", "sticker_agent"),
        ("sticker_ai_edit_vision", "vision", "sticker_agent"),
    ]
    seen_agents: set[str] = set()
    for scene, kind, expected in expected_cases:
        resolved = resolve_usage_agent(scene, kind)
        assert resolved == expected, (
            f"({scene!r}, {kind!r}) -> {resolved!r} != {expected!r}"
        )
        seen_agents.add(resolved)
    assert seen_agents == set(USAGE_AGENTS)

    for g_scene in GLOBAL_USAGE_SCENES:
        assert is_global_usage_scene(g_scene) is True
    for prefixed in (
        "kb_recall_distill",
        "detective_extract",
        "detective_verify",
        "embedding_reembed",
        "embedding_sticker_reembed",
        "vision_custom_probe",
    ):
        assert is_global_usage_scene(prefixed) is True
    assert is_global_usage_scene("profile_compress") is False
    assert is_global_usage_scene("chat_reply") is False
    assert is_global_usage_scene("director") is False


async def test_model_call_scope_persona_id_and_bot_context_resolution(
    tmp_path: Path,
) -> None:
    assert get_current_persona_id() is None
    assert get_current_session_key() is None
    with model_call_scope(session_key="group:g_test", persona_id="persona_alpha"):
        assert get_current_session_key() == "group:g_test"
        assert get_current_persona_id() == "persona_alpha"
        with model_call_scope(persona_id="persona_beta"):
            assert get_current_persona_id() == "persona_beta"
        assert get_current_persona_id() == "persona_alpha"
    assert get_current_persona_id() is None

    cfg = AppConfig(
        db={"path": tmp_path / "bot_ctx.db"},
        vision={"enabled": False},
        memory={"enabled": False},
        stickers={"enabled": False},
        proactive={"enabled": False},
        diary={"enabled": False},
        signature={"enabled": False},
        web_search={"enabled": False},
        trace={"enabled": False},
        session={
            "prompts_dir": tmp_path / "prompts",
            "default_persona_id": "persona_default",
        },
    )
    bot = SpectraBot(cfg)
    await bot.start()
    try:
        assert bot._persona_store is not None
        assert bot.usage_store is not None
        await bot._persona_store.create_persona(
            persona_id="persona_default", system_prompt="default"
        )
        await bot._persona_store.create_persona(
            persona_id="persona_alpha", system_prompt="alpha"
        )
        await bot._persona_store.set_binding("group", "group_test_1", "persona_alpha")

        # 1. Explicit persona_id in model_call_scope
        with model_call_scope(
            session_key="group:group_test_1", persona_id="persona_alpha"
        ):
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="llm", scene="chat_reply", model="gpt-5", input_tokens=100
                )
            )
            # Global scene must NOT be polluted by persona_id!
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="vision", scene="vision_inbound", model="v-1", input_tokens=200
                )
            )
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="embedding",
                    scene="embedding_memory",
                    model="e-1",
                    input_tokens=50,
                )
            )

        # 2. session_key fallback (group binding, private default, diary default)
        with model_call_scope(session_key="group:group_test_1"):
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="director", scene="director", model="dir-1", input_tokens=300
                )
            )
        with model_call_scope(session_key="private:user_test_1"):
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="llm", scene="proactive", model="gpt-5", input_tokens=120
                )
            )
        with model_call_scope(session_key="diary:2026-07-01"):
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="llm", scene="diary_summary", model="gpt-5", input_tokens=150
                )
            )

        summary = await bot.usage_store.query_summary(window="all")
        by_pid = {r["persona_id"]: r for r in summary["by_persona"]}
        assert by_pid["persona_alpha"]["input_tokens"] == 400
        assert by_pid["persona_default"]["input_tokens"] == 270
        assert by_pid[""]["input_tokens"] == 250
    finally:
        await bot.close()


async def test_owner_notify_turn_attributes_usage_to_owner_persona(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from spectra.owner_channel import OwnerDeliveryResult

    cfg = AppConfig(
        db={"path": tmp_path / "owner_notify.db"},
        access={"owner_qq": "owner_user_test"},
        vision={"enabled": False},
        memory={"enabled": False},
        stickers={"enabled": False},
        proactive={"enabled": False},
        diary={"enabled": False},
        signature={"enabled": False},
        web_search={"enabled": False},
        trace={"enabled": False},
        session={
            "prompts_dir": tmp_path / "prompts",
            "default_persona_id": "persona_default",
        },
    )
    bot = SpectraBot(cfg)
    await bot.start()
    try:
        assert bot._persona_store is not None
        assert bot.usage_store is not None
        await bot._persona_store.create_persona(
            persona_id="persona_owner", system_prompt="owner persona"
        )
        await bot._persona_store.set_binding(
            "private", "owner_user_test", "persona_owner"
        )

        class _StubLLM:
            async def run_tool_loop(self, messages: Any, **kwargs: Any) -> Any:
                assert get_current_persona_id() == "persona_owner"
                assert get_current_session_key() == "private:owner_user_test"
                await bot._record_usage_with_context(
                    UsageRecord(
                        kind="llm",
                        scene=kwargs.get("scene", "owner_notify"),
                        model="gpt-5",
                        input_tokens=450,
                        cached_tokens=300,
                        output_tokens=90,
                        latency_ms=250.0,
                    )
                )
                return SimpleNamespace(
                    content="早安汇报完成",
                    messages=list(messages),
                    model="gpt-5",
                    steps=1,
                    usage=SimpleNamespace(input_other=150, input_cached=300, output=90),
                )

        class _StubChannel:
            async def send_direct(self, _msg: Any) -> OwnerDeliveryResult:
                return OwnerDeliveryResult(ok=True, transport="stub")

        orig_llm = bot._llm_client
        orig_channel = bot._owner_channel
        bot._llm_client = _StubLLM()  # type: ignore[assignment]
        bot._owner_channel = _StubChannel()  # type: ignore[assignment]
        try:
            res = await bot._run_owner_notify_turn(
                "diary_morning_brief",
                {"brief": "昨日一切顺利"},
                "report",
                {},
            )
            assert res.ok
        finally:
            bot._llm_client = orig_llm
            bot._owner_channel = orig_channel

        summary = await bot.usage_store.query_summary(window="all")
        by_pid = {r["persona_id"]: r for r in summary["by_persona"]}
        assert "persona_owner" in by_pid
        assert by_pid["persona_owner"]["input_tokens"] == 450
        assert "" not in by_pid
    finally:
        await bot.close()


async def test_webui_api_usage_filters_and_enrichment(tmp_path: Path) -> None:
    db_path = tmp_path / "webui_v2.db"
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(
            db={"path": db_path},
            webui={"enabled": True, "auth_token": "tok-v2"},
            session={"prompts_dir": tmp_path / "prompts", "timezone": "Asia/Shanghai"},
            trace={"enabled": False},
        ),
        cfg_path,
    )

    async with Database(db_path) as db:
        p_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await p_store.init()
        await p_store.create_persona(persona_id="persona_alpha", system_prompt="alpha")
        await p_store.create_persona(persona_id="persona_idle", system_prompt="idle")

        u_store = UsageStore(db)
        await u_store.init()
        await u_store.record(
            UsageRecord(
                kind="director",
                scene="director",
                model="dir-model",
                input_tokens=1000,
                cached_tokens=800,
                output_tokens=100,
                latency_ms=400.0,
                persona_id="persona_alpha",
            )
        )
        await u_store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=500,
                cached_tokens=250,
                output_tokens=150,
                reasoning_tokens=30,
                latency_ms=900.0,
                persona_id="persona_alpha",
            )
        )
        await u_store.record(
            UsageRecord(
                kind="vision",
                scene="vision_inbound",
                model="vlm-1",
                input_tokens=300,
                cached_tokens=0,
                output_tokens=50,
                latency_ms=600.0,
                persona_id="",
            )
        )
        await u_store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=200,
                cached_tokens=0,
                output_tokens=40,
                latency_ms=300.0,
                persona_id="persona_deleted_old",
            )
        )

        app = create_webui_app(
            WebUIConfig(auth_token="tok-v2"),
            config_path=cfg_path,
            bot_running=True,
            usage_store=u_store,
            persona_store=p_store,
        )
        headers = {"Authorization": "Bearer tok-v2"}
        async with app.test_app():
            c = app.test_client()
            assert (
                await c.get("/api/usage?agent=invalid_agent", headers=headers)
            ).status_code == 400

            all_resp = await c.get("/api/usage?window=today", headers=headers)
            assert all_resp.status_code == 200
            data = await all_resp.get_json()
            assert data["agent"] == "all"
            assert data["persona"] == "all"
            assert data["totals"]["request_count"] == 4
            assert len(data["agent_distribution"]) == 3

            # by_agent includes avg metrics and nested scenes with models list
            by_agent = {a["agent"]: a for a in data["by_agent"]}
            assert set(by_agent.keys()) == {"director", "speaker", "vision"}
            assert by_agent["director"]["avg_input_tokens"] == 1000.0
            assert by_agent["director"]["scenes"][0]["models"] == ["dir-model"]
            assert by_agent["speaker"]["scenes"][0]["scene"] == "chat_reply"
            assert by_agent["speaker"]["scenes"][0]["models"] == ["gpt-5"]

            # by_persona includes persona_name (global & deleted persona fallback)
            by_persona = {p["persona_id"]: p for p in data["by_persona"]}
            assert by_persona["persona_alpha"]["persona_name"] == "persona_alpha"
            assert by_persona[""]["persona_name"] == "全局后台 / 历史未归属"
            assert (
                by_persona["persona_deleted_old"]["persona_name"]
                == "persona_deleted_old"
            )

            # available_personas includes idle persona with has_usage=False
            avail = {p["persona_id"]: p for p in data["available_personas"]}
            assert avail["persona_idle"]["has_usage"] is False
            assert avail["persona_alpha"]["has_usage"] is True
            assert avail[""]["has_usage"] is True

            # series points include uncached_input_tokens and cache_hit_rate
            active_pts = [pt for pt in data["series"] if pt["request_count"] > 0]
            assert len(active_pts) == 1
            assert active_pts[0]["uncached_input_tokens"] == 950
            assert active_pts[0]["cache_hit_rate"] == round(1050 / 2000, 4)

            # Combined filter: persona=persona_alpha & agent=director
            # agent_distribution still contains both director & speaker!
            combo = await (
                await c.get(
                    "/api/usage?window=today&persona=persona_alpha&agent=director",
                    headers=headers,
                )
            ).get_json()
            assert combo["totals"]["request_count"] == 1
            assert combo["totals"]["input_tokens"] == 1000
            assert {a["agent"] for a in combo["agent_distribution"]} == {
                "director",
                "speaker",
            }

            # Global bucket filter (case-insensitive __global__)
            glob = await (
                await c.get(
                    "/api/usage?window=today&persona=__global__",
                    headers=headers,
                )
            ).get_json()
            assert glob["totals"]["request_count"] == 1
            assert glob["by_agent"][0]["agent"] == "vision"

            glob_upper = await (
                await c.get(
                    "/api/usage?window=today&persona=__GLOBAL__",
                    headers=headers,
                )
            ).get_json()
            assert glob_upper["persona"] == "__global__"
            assert glob_upper["totals"]["request_count"] == 1


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_usage_v2_runtime_in_node() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    node_bin = shutil.which("node") or "node"
    chk = subprocess.run(
        [node_bin, "--check", str(js_path)], capture_output=True, text=True
    )
    assert chk.returncode == 0, chk.stderr

    harness = r"""
import fs from "node:fs";
import vm from "node:vm";

const src = fs.readFileSync(process.argv[1], "utf8");

function extractBlock(re) {
  const m = re.exec(src);
  if (!m) throw new Error(`Block not found: ${re}`);
  let idx = m.index;
  let braceStart = src.indexOf("{", idx);
  let depth = 0;
  for (let i = braceStart; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") {
      depth--;
      if (depth === 0) {
        const tail = src[i + 1] === ";" ? i + 2 : i + 1;
        return src
          .slice(idx, tail)
          .replace(/^export\s+const\s+/, "var ")
          .replace(/^export\s+/, "");
      }
    }
  }
  throw new Error(`Unclosed block: ${re}`);
}

const bundle = [
  extractBlock(/export const USAGE_SCENE_LABELS\s*=/),
  extractBlock(/const USAGE_KIND_META\s*=/),
  extractBlock(/export const USAGE_AGENT_META\s*=/),
  extractBlock(/export function formatUsageSceneLabel\s*\(/),
  extractBlock(/export function formatUsageAgentLabel\s*\(/),
  extractBlock(/export function classifyCacheHitTier\s*\(/),
  extractBlock(/export function formatFullNumber\s*\(/),
  extractBlock(/export function formatCompactNumber\s*\(/),
  extractBlock(/export function formatCacheHitRate\s*\(/),
  extractBlock(/export function formatLatencyMs\s*\(/),
  extractBlock(/function syncUsageFilterTabsDom\s*\(/),
  extractBlock(/function makeUsageKindBadge\s*\(/),
  extractBlock(/function applyCacheHitTierClass\s*\(/),
  extractBlock(/function buildUsageShareCell\s*\(/),
  extractBlock(/function getUsagePersonaFilterValue\s*\(/),
  extractBlock(/function getUsagePersonaScopeLabel\s*\(/),
  extractBlock(/function syncUsagePersonaSelectOptions\s*\(/),
  extractBlock(/function renderUsageAgentDistribution\s*\(/),
  extractBlock(/function renderUsageTrendChart\s*\(/),
  extractBlock(/function renderUsagePersonaTable\s*\(/),
  extractBlock(/function renderUsageAgentTable\s*\(/),
  extractBlock(/function renderUsage\s*\(/),
  extractBlock(/async function loadUsage\s*\(/),
].join("\n\n");

class FakeClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromStr(str) {
    this._set = new Set(String(str || "").split(/\s+/).filter(Boolean));
  }
  _syncToStr() {
    this._el._className = Array.from(this._set).join(" ");
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._syncToStr();
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._syncToStr();
  }
  toggle(name, force) {
    const active = force === undefined ? !this._set.has(name) : Boolean(force);
    if (active) this._set.add(name);
    else this._set.delete(name);
    this._syncToStr();
    return active;
  }
  contains(name) {
    return this._set.has(name);
  }
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag || "div").toUpperCase();
    this._className = "";
    this.classList = new FakeClassList(this);
    this.attrs = {};
    this.style = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.value = "";
    this.disabled = false;
    this.title = "";
  }
  get className() {
    return this._className;
  }
  set className(val) {
    this._className = String(val || "");
    this.classList._syncFromStr(this._className);
  }
  get textContent() {
    return this._text;
  }
  set textContent(val) {
    this._text = String(val ?? "");
    if (this._text === "") this.children = [];
  }
  get options() {
    return this.children.filter((c) => c.tagName === "OPTION");
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
  }
  getAttribute(k) {
    return k in this.attrs ? this.attrs[k] : null;
  }
  appendChild(child) {
    if (child && child.tagName === "#FRAGMENT") {
      for (const c of child.children) this.appendChild(c);
      return child;
    }
    if (typeof child === "string") {
      this._text += child;
      return child;
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...items) {
    for (const it of items) this.appendChild(it);
  }
  querySelectorAll(sel) {
    const out = [];
    const attrMatch = /^\[([a-zA-Z0-9_-]+)\]$/.exec(sel);
    const clsMatch = /^\.([a-zA-Z0-9_-]+)$/.exec(sel);
    const walk = (node) => {
      for (const c of node.children) {
        if (attrMatch && c.getAttribute(attrMatch[1]) !== null) out.push(c);
        else if (clsMatch && c.classList.contains(clsMatch[1])) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
}

const document = {
  createElement: (tag) => new FakeElement(tag),
  createDocumentFragment: () => new FakeElement("#FRAGMENT"),
};

const els = {
  usageTimezonePill: new FakeElement("span"),
  btnUsageRefresh: new FakeElement("button"),
  usageWindowTabs: new FakeElement("div"),
  usageAgentTabs: new FakeElement("div"),
  usagePersonaSelect: new FakeElement("select"),
  usageAgentDistBar: new FakeElement("div"),
  usageAgentDistLegend: new FakeElement("div"),
  usageAgentDistHint: new FakeElement("span"),
  usageKpiGrid: new FakeElement("div"),
  usageChartMetricPill: new FakeElement("span"),
  usageChartModeTabs: new FakeElement("div"),
  usageChartLegend: new FakeElement("div"),
  usageTrendChart: new FakeElement("div"),
  usagePersonaCount: new FakeElement("span"),
  usagePersonaTable: new FakeElement("div"),
  usageAgentCount: new FakeElement("span"),
  usageAgentTable: new FakeElement("div"),
  usageModelCount: new FakeElement("span"),
  usageModelTable: new FakeElement("div"),
};

for (const w of ["today", "7d", "30d", "all"]) {
  const b = new FakeElement("button");
  b.setAttribute("data-usage-window", w);
  els.usageWindowTabs.appendChild(b);
}
for (const a of [
  "all", "speaker", "director", "vision",
  "memory", "profile", "diary", "jev", "embedding_kb",
]) {
  const b = new FakeElement("button");
  b.setAttribute("data-usage-agent", a);
  els.usageAgentTabs.appendChild(b);
}
for (const m of ["tokens", "cache", "requests"]) {
  const b = new FakeElement("button");
  b.setAttribute("data-usage-chart-mode", m);
  els.usageChartModeTabs.appendChild(b);
}

const fetchedUrls = [];
const sampleData = {
  window: "today",
  kind: "all",
  agent: "all",
  persona: "all",
  timezone: "Asia/Shanghai",
  totals: {
    request_count: 10,
    success_count: 9,
    error_count: 1,
    local_cache_hits: 2,
    input_tokens: 10000,
    cached_tokens: 7500,
    output_tokens: 1200,
    reasoning_tokens: 200,
    total_tokens: 11200,
    cache_hit_rate: 0.75,
    avg_latency_ms: 420.5,
  },
  agent_distribution: [
    { agent: "director", request_count: 6, total_tokens: 8000 },
    { agent: "speaker", request_count: 4, total_tokens: 3200 },
  ],
  by_persona: [
    {
      persona_id: "persona_alpha",
      persona_name: "测试角色甲",
      request_count: 8,
      error_count: 0,
      input_tokens: 8000,
      cached_tokens: 6400,
      output_tokens: 1000,
      reasoning_tokens: 150,
      total_tokens: 9000,
      cache_hit_rate: 0.8,
      avg_input_tokens: 1000,
      avg_output_tokens: 125,
    },
    {
      persona_id: "",
      persona_name: "全局后台 / 历史未归属",
      request_count: 2,
      error_count: 1,
      input_tokens: 2000,
      cached_tokens: 1100,
      output_tokens: 200,
      reasoning_tokens: 50,
      total_tokens: 2200,
      cache_hit_rate: 0.55,
      avg_input_tokens: 1000,
      avg_output_tokens: 100,
    },
  ],
  available_personas: [
    { persona_id: "persona_alpha", persona_name: "测试角色甲", has_usage: true },
    { persona_id: "persona_beta", persona_name: "测试角色乙", has_usage: false },
    { persona_id: "", persona_name: "全局后台 / 历史未归属", has_usage: true },
  ],
  by_agent: [
    {
      agent: "director",
      request_count: 6,
      error_count: 0,
      local_cache_hits: 0,
      input_tokens: 7200,
      cached_tokens: 5800,
      output_tokens: 800,
      reasoning_tokens: 0,
      total_tokens: 8000,
      cache_hit_rate: 0.8056,
      avg_latency_ms: 350.0,
      avg_input_tokens: 1200,
      avg_output_tokens: 133.3,
      scenes: [
        {
          scene: "director",
          kind: "director",
          models: ["dir-model"],
          request_count: 6,
          error_count: 0,
          local_cache_hits: 0,
          input_tokens: 7200,
          cached_tokens: 5800,
          output_tokens: 800,
          reasoning_tokens: 0,
          total_tokens: 8000,
          cache_hit_rate: 0.8056,
          avg_latency_ms: 350.0,
        },
      ],
    },
  ],
  by_model: [
    {
      kind: "director",
      model: "dir-model",
      request_count: 6,
      error_count: 0,
      input_tokens: 7200,
      cached_tokens: 5800,
      output_tokens: 800,
      reasoning_tokens: 0,
      total_tokens: 8000,
      cache_hit_rate: 0.8056,
      avg_latency_ms: 350.0,
    },
  ],
  series: [
    {
      label: "10:00",
      bucket_ts: 1782871200,
      request_count: 6,
      error_count: 0,
      local_cache_hits: 0,
      input_tokens: 6000,
      cached_tokens: 4800,
      uncached_input_tokens: 1200,
      output_tokens: 700,
      total_tokens: 6700,
      cache_hit_rate: 0.8,
    },
    {
      label: "11:00",
      bucket_ts: 1782874800,
      request_count: 4,
      error_count: 1,
      local_cache_hits: 2,
      input_tokens: 4000,
      cached_tokens: 1000,
      uncached_input_tokens: 3000,
      output_tokens: 500,
      total_tokens: 4500,
      cache_hit_rate: 0.25,
    },
  ],
};

const state = {
  usageWindow: "today",
  usageKind: "all",
  usageAgent: "all",
  usagePersona: "all",
  usageChartMode: "tokens",
  usageExpandedAgents: new Set(),
  usageData: null,
  usageLoading: false,
  usageReqSeq: 0,
};

const ctx = {
  document,
  els,
  state,
  URLSearchParams,
  makeDiaryBadge: (text, cls) => {
    const s = new FakeElement("span");
    s.className = cls;
    s.textContent = text;
    return s;
  },
  apiFetch: async (url) => {
    fetchedUrls.push(url);
    return { ok: true, status: 200, data: sampleData };
  },
  openAuthModal: () => {},
  showToast: () => {},
};
vm.createContext(ctx);
vm.runInContext(bundle, ctx);

// 1. Validate USAGE_AGENT_META covers all 9 agents
const agents = Object.keys(ctx.USAGE_AGENT_META);
if (agents.length !== 9) throw new Error(`Expected 9 agents, got ${agents.length}`);
if (ctx.classifyCacheHitTier(0.75) !== "high") throw new Error("Expected high tier");
if (ctx.classifyCacheHitTier(0.5) !== "mid") throw new Error("Expected mid tier");
if (ctx.classifyCacheHitTier(0.2) !== "low") throw new Error("Expected low tier");

// 2. loadUsage + renderUsage in default stacked tokens mode
await ctx.loadUsage();
if (!fetchedUrls[0].includes("agent=all") || !fetchedUrls[0].includes("persona=all")) {
  throw new Error(`Unexpected query: ${fetchedUrls[0]}`);
}
if (els.usageAgentDistBar.children.length !== 2) {
  throw new Error("Expected 2 agent distribution segments");
}
if (els.usagePersonaSelect.options.length !== 4) {
  throw new Error(
    `Expected 4 persona options, got ${els.usagePersonaSelect.options.length}`
  );
}
const stacks = els.usageTrendChart.querySelectorAll(".usage-bar-stack");
if (stacks.length !== 2) {
  throw new Error(`Expected 2 stacked bars, got ${stacks.length}`);
}
const cachedSegs = els.usageTrendChart.querySelectorAll(".is-cached");
if (cachedSegs.length !== 2) throw new Error("Expected 2 cached input segments");

// 3. Switch chart mode to cache & requests
state.usageChartMode = "cache";
ctx.renderUsageTrendChart(sampleData);
if (els.usageTrendChart.querySelectorAll(".is-tier-high").length !== 1) {
  throw new Error("Expected 1 high-tier cache bar");
}
if (els.usageTrendChart.querySelectorAll(".is-tier-low").length !== 1) {
  throw new Error("Expected 1 low-tier cache bar");
}
state.usageChartMode = "requests";
ctx.renderUsageTrendChart(sampleData);
if (els.usageTrendChart.querySelectorAll(".usage-bar-fill").length !== 2) {
  throw new Error("Expected 2 request bars");
}

// 4. Accordion expand of agent child scenes
if (els.usageAgentTable.querySelectorAll(".usage-scene-subrow").length !== 0) {
  throw new Error("Subrows should start collapsed");
}
state.usageExpandedAgents.add("director");
ctx.renderUsageAgentTable(sampleData, true, 11200);
if (els.usageAgentTable.querySelectorAll(".usage-scene-subrow").length !== 1) {
  throw new Error("Expected 1 expanded scene subrow");
}

// 5. Director kind badge rendered in model table
if (els.usageModelTable.querySelectorAll(".is-director").length !== 1) {
  throw new Error("Expected Director kind badge in model table");
}

console.log("OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", harness, str(js_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    )
    assert "OK" in proc.stdout
