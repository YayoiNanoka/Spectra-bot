"""Tests for PR #120: full-repo trace/usage audit fixes, 3-bucket retention,
recall_top_k=24, dual-field token usage parsing, and preset high_effort isolation.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from spectra.character_detective import CharacterDetective, DetectiveRequest
from spectra.config import (
    HOT_RELOAD_STICKERS_FIELDS,
    AppConfig,
    EmbeddingConfig,
    KBConfig,
    LLMConfig,
    MemoryConfig,
    ModelPresetConfig,
    StickerConfig,
    VisionConfig,
    WebUIConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.embedding import EmbeddingResult
from spectra.gate import EntryGate
from spectra.jev import JevStickerSelectResult
from spectra.kb import KBWebDistiller, KnowledgeBase
from spectra.llm import LLMClient
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.model_calls import (
    BACKGROUND_TRACE_PREFIXES,
    EMBEDDING_BUCKET_SCENES,
    PROTECTED_BACKGROUND_SCENES,
    ModelCallStore,
    is_background_trace_id,
)
from spectra.model_transport import (
    ModelCallEvent,
    TokenUsage,
    get_current_persona_id,
    get_current_session_key,
    get_current_trace_id,
    get_global_model_call_observer,
    model_call_scope,
    parse_token_usage,
    set_global_model_call_observer,
)
from spectra.stickers import StickerStore
from spectra.usage import UsageStore, is_global_usage_scene, resolve_usage_agent
from spectra.webui import create_webui_app


def _make_png(seed: int = 1) -> bytes:
    img = Image.new("RGBA", (32, 32), (240, 240, 240, 255))
    px = img.load()
    assert px is not None
    for y in range(32):
        for x in range(32):
            v = ((x * (seed + 3) + y * (seed * 7 + 5)) * 29 + seed * 17) % 256
            px[x, y] = (v, (v * 3 + seed * 11) % 256, (v * 5 + seed * 19) % 256, 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _ev(
    *,
    scene: str,
    trace_id: str | None = None,
    session_key: str | None = "group:1001",
) -> ModelCallEvent:
    return ModelCallEvent(
        trace_id=trace_id,
        session_key=session_key,
        scene=scene,
        role_label=scene,
        protocol="openai_chat",
        provider_host="api.example.test",
        endpoint_path="/v1/chat/completions",
        model="test-model",
        status="ok",
        http_status=200,
        started_at=time.time(),
        latency_ms=12.5,
        usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        request_payload={"messages": []},
        response_payload={"choices": []},
        reasoning_content="",
        output_text="ok",
        error_code="",
        error_body="",
    )


# ---------------------------------------------------------------------------
# 1. parse_token_usage dual-field non-zero priority (MicuAPI bug)
# ---------------------------------------------------------------------------


def test_parse_token_usage_prefers_positive_over_zero_duplicate_field() -> None:
    """When output_tokens=0 and completion_tokens>0 (MicuAPI), use completion_tokens."""
    u1 = parse_token_usage(
        {
            "input_tokens": 0,
            "prompt_tokens": 120,
            "output_tokens": 0,
            "completion_tokens": 4,
            "total_tokens": 124,
        }
    )
    assert u1.input_tokens == 120
    assert u1.output_tokens == 4
    assert u1.total_tokens == 124

    # When primary field is already positive, it still wins.
    u2 = parse_token_usage(
        {
            "input_tokens": 50,
            "prompt_tokens": 120,
            "output_tokens": 9,
            "completion_tokens": 4,
        }
    )
    assert u2.input_tokens == 50
    assert u2.output_tokens == 9
    assert u2.total_tokens == 59

    # When both are zero, returns 0 cleanly.
    u3 = parse_token_usage(
        {
            "input_tokens": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "completion_tokens": 0,
        }
    )
    assert u3.input_tokens == 0
    assert u3.output_tokens == 0


# ---------------------------------------------------------------------------
# 2. LLMConfig._merge_preset high_effort isolation for non-reasoning presets
# ---------------------------------------------------------------------------


def test_merge_preset_high_effort_does_not_leak_to_non_reasoning_preset() -> None:
    """Presets with empty default/high effort must keep high_effort=''."""
    cfg = LLMConfig(
        base_url="https://global.example/v1",
        api_key="sk-global",
        model="gpt-5",
        default_effort="medium",
        high_effort="high",
        presets={
            "claude": ModelPresetConfig(
                name="Claude",
                model="claude-sonnet-4-6",
                default_effort="",
                high_effort="",
            ),
            "claude_explicit_high": ModelPresetConfig(
                name="Claude High",
                model="claude-opus-4-6",
                default_effort="",
                high_effort="xhigh",
            ),
            "reasoning_inherit": ModelPresetConfig(
                name="Reasoning Inherit",
                model="o3-mini",
                default_effort="low",
                high_effort="",
            ),
            "reasoning_explicit": ModelPresetConfig(
                name="Reasoning Explicit",
                model="o3",
                default_effort="low",
                high_effort="xhigh",
            ),
        },
    )

    _, claude_cfg = cfg.resolve_preset_by_id("claude")
    assert claude_cfg.default_effort == ""
    assert claude_cfg.high_effort == ""

    _, explicit_high_cfg = cfg.resolve_preset_by_id("claude_explicit_high")
    assert explicit_high_cfg.default_effort == ""
    assert explicit_high_cfg.high_effort == "xhigh"

    _, inherit_cfg = cfg.resolve_preset_by_id("reasoning_inherit")
    assert inherit_cfg.default_effort == "low"
    assert inherit_cfg.high_effort == "high"

    _, explicit_cfg = cfg.resolve_preset_by_id("reasoning_explicit")
    assert explicit_cfg.default_effort == "low"
    assert explicit_cfg.high_effort == "xhigh"


# ---------------------------------------------------------------------------
# 3. recall_top_k=24 default, hot-reload, and wide recall respect
# ---------------------------------------------------------------------------


def test_sticker_recall_top_k_default_24_and_hot_reload() -> None:
    assert StickerConfig().recall_top_k == 24
    assert {
        "recall_top_k",
        "min_similarity",
        "cooldown_seconds",
    } <= HOT_RELOAD_STICKERS_FIELDS

    base = AppConfig()
    updated = base.model_copy(
        update={
            "stickers": base.stickers.model_copy(
                update={
                    "recall_top_k": 20,
                    "min_similarity": 0.3,
                    "cooldown_seconds": 300,
                }
            )
        }
    )
    assert config_change_requires_restart(base, updated) is False

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    example_data = json.loads(example_path.read_text(encoding="utf-8"))
    assert example_data["stickers"]["recall_top_k"] == 24


@pytest.mark.asyncio
async def test_sticker_wide_recall_respects_configured_recall_top_k(
    tmp_path: Path,
) -> None:
    """When pool > 48, wide recall uses configured recall_top_k (e.g. 24 or 10)."""

    class _FakeEmbedder:
        def __init__(self) -> None:
            self.config = EmbeddingConfig(
                model="fake-emb", dimensions=4, api_key="sk-test"
            )

        async def embed_one(self, text: str, **kwargs: Any) -> EmbeddingResult:
            import struct

            blob = struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)
            return EmbeddingResult(
                blob=blob,
                dimension=4,
                model_tag="fake-emb:4",
            )

    class _CapturingJev:
        def __init__(self) -> None:
            self.last_candidate_count = 0

        async def select_sticker(self, **kwargs: Any) -> JevStickerSelectResult:
            cands = kwargs.get("candidates") or ()
            self.last_candidate_count = len(cands)
            return JevStickerSelectResult(
                selected_index=0 if cands else None,
                selected_key="1" if cands else "none",
                degraded=False,
            )

    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        recall_top_k=24,
        min_similarity=0.05,
        cooldown_seconds=0,
        jev_select_enabled=True,
    )
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=_FakeEmbedder())  # type: ignore[arg-type]
        await store.init()
        for i in range(52):
            rec, st = await store.add_sticker_bytes(
                _make_png(i + 1),
                description=f"测试表情{i}",
                emotion_tags=["开心"],
                usage_scenarios=["闲聊"],
                use_vlm=False,
            )
            assert st == "added" and rec is not None

        jev = _CapturingJev()
        await store.resolve_stickers_for_queries(
            ["开心"],
            group_id=None,
            user_id="10001",
            jev_client=jev,  # type: ignore[arg-type]
        )
        assert jev.last_candidate_count == 24

        # Lowering recall_top_k to 10 (via hot-reload mutation) must be respected.
        cfg.recall_top_k = 10
        await store.resolve_stickers_for_queries(
            ["开心"],
            group_id=None,
            user_id="10001",
            jev_client=jev,  # type: ignore[arg-type]
        )
        assert jev.last_candidate_count == 10


# ---------------------------------------------------------------------------
# 4. ModelCallStore 3-bucket retention & BACKGROUND_TRACE_PREFIXES
# ---------------------------------------------------------------------------


def test_model_call_store_three_bucket_retention_and_prefixes(tmp_path: Path) -> None:
    expected_prefixes = (
        "diary:",
        "profile:",
        "memory:",
        "kb:",
        "detective:",
        "reembed:",
        "sticker:",
        "sticker_collect:",
        "sticker_agent:",
        "sticker_ai:",
        "preset_test:",
    )
    assert BACKGROUND_TRACE_PREFIXES == expected_prefixes
    assert EMBEDDING_BUCKET_SCENES == frozenset({"embedding_memory"})
    assert {
        "critic_gate",
        "owner_notify",
        "bedtime_goodnight",
        "proactive",
        "jev_sticker",
        "jev_sticker_collect",
        "sticker_ai_edit",
        "sticker_ai_edit_vision",
        "vision_sticker",
        "embedding_sticker",
        "embedding_sticker_reembed",
        "kb_web_distill",
        "kb_public_ref_fallback",
        "kb_same_referent",
        "embedding_kb",
        "detective_extract",
        "detective_verify",
        "preset_test",
    } <= PROTECTED_BACKGROUND_SCENES

    for prefix in expected_prefixes:
        assert is_background_trace_id(f"{prefix}abc123") is True
    assert is_background_trace_id("live-turn-123") is False

    # Verify defaults (8000 / 2000 / 2000)
    default_store = ModelCallStore(tmp_path / "defaults.db")
    try:
        assert default_store._max_rows == 8000
        assert default_store._protected_max_rows == 2000
        assert default_store._embedding_max_rows == 2000
    finally:
        default_store.close()

    # Verify 3-bucket isolation: flooding embedding_memory cannot evict normal/protected
    store = ModelCallStore(
        tmp_path / "three_bucket.db",
        max_rows=3,
        protected_max_rows=3,
        embedding_max_rows=2,
        prune_every=1,
    )
    try:
        p_ids = [
            store.record(_ev(scene="critic_gate", trace_id="turn-1")),
            store.record(_ev(scene="kb_web_distill", trace_id="kb:abcd1234")),
            store.record(_ev(scene="preset_test", trace_id="preset_test:p1:ef567890")),
        ]
        n_ids = [
            store.record(_ev(scene="director", trace_id=f"turn-{i}")) for i in range(3)
        ]
        # Flood 8 embedding_memory rows
        e_ids = [
            store.record(_ev(scene="embedding_memory", trace_id=f"turn-emb-{i}"))
            for i in range(8)
        ]

        # All 3 protected and all 3 normal rows MUST survive!
        for pid in p_ids:
            assert pid and store.get_call_detail(pid) is not None
        for nid in n_ids:
            assert nid and store.get_call_detail(nid) is not None
        # Only latest 2 embedding_memory rows survive
        for old_eid in e_ids[:-2]:
            assert old_eid and store.get_call_detail(old_eid) is None
        for kept_eid in e_ids[-2:]:
            assert kept_eid and store.get_call_detail(kept_eid) is not None

        # background_only list_calls dynamically includes new prefixes,
        # escapes wildcards, and matches case-sensitively
        store.record(_ev(scene="director", trace_id="presetXtest:not-bg"))
        store.record(_ev(scene="director", trace_id="KB:upper-not-bg"))
        bg_rows = store.list_calls(background_only=True, limit=50)
        bg_tids = {r["trace_id"] for r in bg_rows}
        assert "kb:abcd1234" in bg_tids
        assert "preset_test:p1:ef567890" in bg_tids
        assert "turn-1" not in bg_tids
        assert "presetXtest:not-bg" not in bg_tids
        assert "KB:upper-not-bg" not in bg_tids
    finally:
        store.close()

    # Small max_rows still enforces independent 3-bucket retention (P2-1)
    small_store = ModelCallStore(tmp_path / "small.db", max_rows=3, prune_every=1)
    try:
        p_id = small_store.record(_ev(scene="diary_summary", trace_id="diary:1"))
        e_id = small_store.record(_ev(scene="embedding_memory", trace_id="t-emb"))
        n_ids = [
            small_store.record(_ev(scene="director", trace_id=f"t-n-{i}"))
            for i in range(5)
        ]
        assert p_id and small_store.get_call_detail(p_id) is not None
        assert e_id and small_store.get_call_detail(e_id) is not None
        for old_nid in n_ids[:-3]:
            assert old_nid and small_store.get_call_detail(old_nid) is None
        for kept_nid in n_ids[-3:]:
            assert kept_nid and small_store.get_call_detail(kept_nid) is not None
    finally:
        small_store.close()


# ---------------------------------------------------------------------------
# 5. Usage scene mapping & WebUI JS scene labels/meta
# ---------------------------------------------------------------------------


def test_usage_scene_mapping_and_webui_js_labels() -> None:
    assert is_global_usage_scene("preset_test") is True
    assert resolve_usage_agent("preset_test", "llm") == "speaker"
    assert is_global_usage_scene("sticker_ai_edit") is True
    assert resolve_usage_agent("sticker_ai_edit", "llm") == "sticker_agent"
    assert is_global_usage_scene("sticker_ai_edit_vision") is True
    assert resolve_usage_agent("sticker_ai_edit_vision", "vision") == "sticker_agent"

    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    js_text = js_path.read_text(encoding="utf-8")
    for token in (
        'preset_test: "预设连通性测试"',
        'llm: "通用 LLM"',
        'sticker_ai_edit: "表情包 AI 纠错"',
        'sticker_ai_edit_vision: "表情包 AI 看图纠错"',
        'key === "bedtime_goodnight"',
        'key === "critic_gate"',
        'key === "preset_test"',
        'key === "sticker_ai_edit"',
        'key === "sticker_ai_edit_vision"',
    ):
        assert token in js_text

    html_path = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.html"
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert "仅配置常规推理强度时留空才继承全局，两项均留空则不传" in html_text


# ---------------------------------------------------------------------------
# 6. Standalone WebUI observer lifecycle & preset_test dual recording
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_standalone_webui_observer_lifecycle_and_preset_test_dual_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone WebUI registers/restores global observer and logs preset_test to
    both model_calls and model_usage_hourly.
    """
    prev_observer = get_global_model_call_observer()
    set_global_model_call_observer(None)
    try:
        cfg_path = tmp_path / "config.json"
        db_path = tmp_path / "spectra.db"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={
                "db": cfg.db.model_copy(update={"path": str(db_path)}),
                "llm": cfg.llm.model_copy(
                    update={
                        "api_key": "sk-test-key",
                        "base_url": "https://mock.example/v1",
                        "model": "mock-model",
                        "presets": {
                            "p1": ModelPresetConfig(
                                name="Preset 1",
                                model="mock-p1",
                                base_url="https://mock.example/v1",
                                api_key="sk-p1",
                            )
                        },
                    }
                ),
            }
        )
        save_config(cfg, cfg_path)

        # Mock httpx transport for LLMClient inside _test_model_preset
        def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "model": "mock-p1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 2,
                        "total_tokens": 13,
                    },
                },
            )

        created_clients: list[httpx.AsyncClient] = []
        orig_llm_init = LLMClient.__init__

        def _patched_llm_init(self: Any, *args: Any, **kwargs: Any) -> None:
            from openai import AsyncOpenAI

            hc = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
            created_clients.append(hc)
            kwargs["openai_client"] = AsyncOpenAI(
                api_key="sk-p1",
                base_url="https://mock.example/v1",
                http_client=hc,
            )
            orig_llm_init(self, *args, **kwargs)

        monkeypatch.setattr("spectra.webui.LLMClient.__init__", _patched_llm_init)

        app = create_webui_app(WebUIConfig(), config_path=cfg_path)
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.post(
                "/api/model-presets/p1/test",
                headers={"Origin": "http://localhost"},
            )
            assert resp.status_code == 200
            data = await resp.get_json()
            assert data["ok"] is True
            assert data["preset_id"] == "p1"
            assert get_global_model_call_observer() is not None

        # After shutdown (after_serving), owned observer MUST be restored to None.
        assert get_global_model_call_observer() is None

        # Verify model_calls recorded preset_test (2 steps: text + tool probe)
        mc_check = ModelCallStore(db_path, read_only=True)
        try:
            calls = mc_check.list_calls(scene="preset_test", limit=10)
            assert len(calls) == 2
            assert all(c["trace_id"].startswith("preset_test:p1:") for c in calls)
            assert all(c["session_key"] == "preset:p1" for c in calls)
            assert calls[0]["input_tokens"] == 11
            assert calls[0]["output_tokens"] == 2
        finally:
            mc_check.close()

        # Verify model_usage_hourly also recorded preset_test (aggregated 2 steps)
        async with Database(db_path) as db:
            u_store = UsageStore(db)
            await u_store.init()
            rows = await db.fetchall(
                "SELECT scene, model, input_tokens, output_tokens "
                "FROM model_usage_hourly WHERE scene = 'preset_test'"
            )
            assert len(rows) == 1
            assert rows[0]["model"] == "mock-p1"
            assert rows[0]["input_tokens"] == 22
            assert rows[0]["output_tokens"] == 4
    finally:
        for hc in created_clients:
            await hc.aclose()
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_standalone_webui_does_not_clobber_external_observer(
    tmp_path: Path,
) -> None:
    """If an external Bot observer is already registered, WebUI must leave it intact."""
    prev_observer = get_global_model_call_observer()
    external_events: list[ModelCallEvent] = []

    def _external_observer(ev: ModelCallEvent) -> None:
        external_events.append(ev)

    set_global_model_call_observer(_external_observer)
    try:
        cfg_path = tmp_path / "config.json"
        db_path = tmp_path / "spectra.db"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(db_path)})}
        )
        save_config(cfg, cfg_path)

        app = create_webui_app(WebUIConfig(), config_path=cfg_path)
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.get("/api/model-calls")
            assert resp.status_code == 200
            assert get_global_model_call_observer() is _external_observer

        # After shutdown, external observer MUST still be registered!
        assert get_global_model_call_observer() is _external_observer
    finally:
        set_global_model_call_observer(prev_observer)


# ---------------------------------------------------------------------------
# 7. Background task model_call_scope & EntryGate usage_callback passthrough
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_entry_gate_passes_usage_callback_to_owned_jev_client(
    tmp_path: Path,
) -> None:
    cb = AsyncMock()
    cfg = AppConfig()
    async with Database(tmp_path / "gate.db") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        gate = EntryGate(cfg, msg_store, usage_callback=cb)
        try:
            assert gate._jev_client._usage_callback is cb
        finally:
            await gate.close()


@pytest.mark.asyncio
async def test_sticker_and_memory_reembed_and_add_sticker_scopes(
    tmp_path: Path,
) -> None:
    captured_scopes: list[tuple[str | None, str | None, str]] = []

    class _ScopeCapturingEmbedder:
        def __init__(self) -> None:
            self.config = EmbeddingConfig(
                model="emb-v2", dimensions=4, api_key="sk-test"
            )

        def resolve_target_model_tag(self, **kwargs: Any) -> str:
            return "emb-v2:4"

        async def embed_one(
            self, text: str, *, scene: str = "", **kwargs: Any
        ) -> EmbeddingResult:
            import struct

            captured_scopes.append(
                (get_current_trace_id(), get_current_session_key(), scene)
            )
            return EmbeddingResult(
                blob=struct.pack("<4f", 1.0, 0.0, 0.0, 0.0),
                dimension=4,
                model_tag="emb-v2:4",
            )

        async def embed_texts(
            self, texts: list[str], *, scene: str = "", **kwargs: Any
        ) -> list[EmbeddingResult]:
            import struct

            captured_scopes.append(
                (get_current_trace_id(), get_current_session_key(), scene)
            )
            res = EmbeddingResult(
                blob=struct.pack("<4f", 1.0, 0.0, 0.0, 0.0),
                dimension=4,
                model_tag="emb-v2:4",
            )
            return [res for _ in texts]

    embedder = _ScopeCapturingEmbedder()
    async with Database(tmp_path / "scopes.db") as db:
        # 1) add_sticker_bytes without outer trace -> creates sticker:<hex>
        s_cfg = StickerConfig(storage_dir=tmp_path / "stickers")
        s_store = StickerStore(db, s_cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await s_store.init()
        rec, st = await s_store.add_sticker_bytes(
            _make_png(1),
            scope="group:2001",
            description="贴纸1",
            use_vlm=False,
        )
        assert st == "added" and rec is not None
        assert captured_scopes[-1][0] is not None
        assert captured_scopes[-1][0].startswith("sticker:")
        assert captured_scopes[-1][1] == "group:2001"

        # 2) add_sticker_bytes WITH outer trace -> preserves outer trace_id
        with model_call_scope(trace_id="sticker_collect:outer123", session_key="g:1"):
            rec2, st2 = await s_store.add_sticker_bytes(
                _make_png(2),
                scope="group:2001",
                description="贴纸2",
                use_vlm=False,
            )
            assert st2 == "added" and rec2 is not None
        assert captured_scopes[-1][0] == "sticker_collect:outer123"

        # 3) reembed_stale_stickers -> reembed:sticker:<hex>
        await db.execute("UPDATE stickers SET embedding_model = 'old-model'")
        upd, fail = await s_store.reembed_stale_stickers()
        assert upd == 2 and fail == 0
        assert captured_scopes[-1][0] is not None
        assert captured_scopes[-1][0].startswith("reembed:sticker:")
        assert captured_scopes[-1][1] == "reembed:sticker"

        # 4) reembed_stale_memories -> reembed:memory:<hex>
        m_store = MemoryStore(db, MemoryConfig(enabled=True), embedding_client=embedder)  # type: ignore[arg-type]
        await m_store.init()
        await db.execute(
            "INSERT INTO memory_items (source_group_id, owner_user_id, kind, "
            "visibility, content, embedding_model, status, created_at, updated_at) "
            "VALUES ('1001', '2001', 'fact', 'group_only', '喜欢猫', 'old-emb', "
            "'active', 1000, 1000)"
        )
        m_upd, m_fail = await m_store.reembed_stale_memories()
        assert m_upd == 1 and m_fail == 0
        assert captured_scopes[-1][0] is not None
        assert captured_scopes[-1][0].startswith("reembed:memory:")
        assert captured_scopes[-1][1] == "reembed:memory"


@pytest.mark.asyncio
async def test_kb_distiller_and_character_detective_scopes(tmp_path: Path) -> None:
    # 1) KBWebDistiller.run_web_distillation_once creates kb:<hex> when outer is None
    seen_kb_scopes: list[tuple[str | None, str | None]] = []

    async with Database(tmp_path / "kb.db") as db:
        kb = KnowledgeBase(db, KBConfig(enabled=True))
        await kb.init()
        distiller = KBWebDistiller(kb, db)

        orig_scan = distiller._scan_usage_homonym_shadows

        async def _spy_scan(*args: Any, **kwargs: Any) -> int:
            seen_kb_scopes.append((get_current_trace_id(), get_current_session_key()))
            return await orig_scan(*args, **kwargs)

        distiller._scan_usage_homonym_shadows = _spy_scan  # type: ignore[method-assign]
        await distiller.run_web_distillation_once(now=1_700_000_000)
        assert len(seen_kb_scopes) == 1
        assert seen_kb_scopes[0][0] is not None
        assert seen_kb_scopes[0][0].startswith("kb:")
        assert seen_kb_scopes[0][1] == "kb:web_distill"

        # Preserves outer trace_id when already inside one
        with model_call_scope(trace_id="outer-trace-99", session_key="group:1"):
            await distiller.run_web_distillation_once(now=1_700_000_000)
        assert seen_kb_scopes[-1][0] == "outer-trace-99"

    # 2) CharacterDetective._investigate_one creates detective:<hex>
    det_scopes: list[tuple[str | None, str | None]] = []
    detective = CharacterDetective(
        VisionConfig(enabled=True, api_key="sk-test", model="vlm-test"),
        character_kb=AsyncMock(),  # type: ignore[arg-type]
    )

    async def _fake_vlm_json(**kwargs: Any) -> dict[str, Any] | None:
        det_scopes.append((get_current_trace_id(), get_current_session_key()))
        return None  # stop cleanly after step1

    detective._call_vlm_json = _fake_vlm_json  # type: ignore[method-assign]
    req = DetectiveRequest(
        sha256="abc123",
        raw_bytes=_make_png(7),
    )
    outcome = await detective.investigate(req, force=True)
    assert outcome.status == "error"
    assert len(det_scopes) == 1
    assert det_scopes[0][0] is not None
    assert det_scopes[0][0].startswith("detective:")
    assert det_scopes[0][1] == "spectra:detective"


def test_proactive_and_owner_notify_trace_scope_linkage_helpers() -> None:
    """Nested model_call_scope preserves trace_id while adding persona_id."""
    with model_call_scope(trace_id="tr-shared-001", session_key="private:10001"):
        assert get_current_trace_id() == "tr-shared-001"
        assert get_current_session_key() == "private:10001"
        assert get_current_persona_id() is None
        with model_call_scope(persona_id="persona-a"):
            assert get_current_trace_id() == "tr-shared-001"
            assert get_current_session_key() == "private:10001"
            assert get_current_persona_id() == "persona-a"


@pytest.mark.asyncio
async def test_standalone_webui_sticker_store_passes_usage_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_get_sticker_store() wires UsageStore.record_safe into Captioner & Embedder."""
    from spectra.embedding import EmbeddingClient
    from spectra.vision import ImageCaptioner

    captured_callbacks: dict[str, Any] = {}
    orig_cap_init = ImageCaptioner.__init__
    orig_emb_init = EmbeddingClient.__init__

    def _spy_cap_init(self: Any, *args: Any, **kwargs: Any) -> None:
        captured_callbacks["captioner"] = kwargs.get("usage_callback")
        orig_cap_init(self, *args, **kwargs)

    def _spy_emb_init(self: Any, *args: Any, **kwargs: Any) -> None:
        captured_callbacks["embedding"] = kwargs.get("usage_callback")
        orig_emb_init(self, *args, **kwargs)

    monkeypatch.setattr("spectra.webui.ImageCaptioner.__init__", _spy_cap_init)
    monkeypatch.setattr("spectra.webui.EmbeddingClient.__init__", _spy_emb_init)

    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "spectra.db"
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "db": cfg.db.model_copy(update={"path": str(db_path)}),
            "vision": cfg.vision.model_copy(update={"enabled": True}),
            "stickers": cfg.stickers.model_copy(
                update={"storage_dir": tmp_path / "stickers"}
            ),
        }
    )
    save_config(cfg, cfg_path)

    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    async with app.test_app() as test_app:
        client = test_app.test_client()
        resp = await client.get("/api/stickers")
        assert resp.status_code == 200

    assert callable(captured_callbacks.get("captioner"))
    assert callable(captured_callbacks.get("embedding"))
    assert captured_callbacks["captioner"] == captured_callbacks["embedding"]


# ---------------------------------------------------------------------------
# 8. Codex P1/P2 Regressions: P1-1, P1-2, P2-2, P2-3, P2-4, P2-5, P2-6
# ---------------------------------------------------------------------------


def test_p2_2_frontend_js_background_trace_prefixes_match_backend() -> None:
    """Node ESM contract test: webui.js isBackgroundCall matches Python prefixes."""
    import subprocess

    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    js_uri = json.dumps(js_path.as_uri())
    script = f"""
    import {{ isBackgroundCall, isBackgroundTraceId }} from {js_uri};
    const prefixes = {json.dumps(list(BACKGROUND_TRACE_PREFIXES))};
    for (const p of prefixes) {{
      if (!isBackgroundTraceId(p + "abc123")) {{
        throw new Error("Missing prefix: " + p);
      }}
      if (!isBackgroundCall({{ trace_id: p + "abc123" }})) {{
        throw new Error("isBackgroundCall false for: " + p);
      }}
    }}
    if (isBackgroundTraceId("live-turn-1")) {{
      throw new Error("live-turn-1 should not be background");
    }}
    if (isBackgroundTraceId("KB:upper")) {{
      throw new Error("KB:upper should be case-sensitive non-background");
    }}
    console.log("OK");
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


@pytest.mark.asyncio
async def test_p1_2_spectrabot_default_model_call_store_retention(
    tmp_path: Path,
) -> None:
    """Real SpectraBot startup uses 8000 / 2000 / 2000 defaults and honors 0."""
    from spectra.bot import SpectraBot

    db_path = tmp_path / "bot_default.db"
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={"db": cfg.db.model_copy(update={"path": str(db_path)})}
    )
    bot = SpectraBot(cfg, disable_background_schedulers=True)
    await bot.start()
    try:
        assert bot._model_call_store is not None
        assert bot._model_call_store._max_rows == 8000
        assert bot._model_call_store._protected_max_rows == 2000
        assert bot._model_call_store._embedding_max_rows == 2000
    finally:
        await bot.close()

    # Explicit 0 preserves disabled pruning (for replay)
    bot0 = SpectraBot(
        cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(tmp_path / "b0.db")})}
        ),
        model_call_max_rows=0,
        disable_background_schedulers=True,
    )
    await bot0.start()
    try:
        assert bot0._model_call_store is not None
        assert bot0._model_call_store._max_rows == 0
    finally:
        await bot0.close()


def test_p2_5_interleaved_observer_lifecycle_never_restores_closed_store() -> None:
    """WebUI registers -> Bot registers -> WebUI closes -> Bot closes => None."""
    from spectra.model_transport import (
        register_global_model_call_observer,
        unregister_global_model_call_observer,
    )

    prev = get_global_model_call_observer()
    set_global_model_call_observer(None)
    try:
        webui_cb = lambda ev: None  # noqa: E731
        bot_cb = lambda ev: None  # noqa: E731

        t_webui = register_global_model_call_observer(webui_cb, only_if_empty=True)
        assert t_webui is not None
        assert get_global_model_call_observer() is webui_cb

        t_bot = register_global_model_call_observer(bot_cb)
        assert t_bot is not None
        assert get_global_model_call_observer() is bot_cb

        # WebUI shuts down first and closes its store
        assert unregister_global_model_call_observer(t_webui) is True
        assert get_global_model_call_observer() is bot_cb

        # Bot shuts down second: MUST become None, never restore closed webui_cb!
        assert unregister_global_model_call_observer(t_bot) is True
        assert get_global_model_call_observer() is None
    finally:
        set_global_model_call_observer(prev)


@pytest.mark.asyncio
async def test_p1_1_injected_model_call_store_records_without_global_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Injected model_call_store with no global observer still records preset_test."""
    prev_observer = get_global_model_call_observer()
    set_global_model_call_observer(None)
    created_clients: list[httpx.AsyncClient] = []
    injected_store = ModelCallStore(tmp_path / "injected.db")
    try:
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={
                "db": cfg.db.model_copy(update={"path": str(tmp_path / "app.db")}),
                "llm": cfg.llm.model_copy(
                    update={
                        "api_key": "sk-test",
                        "base_url": "https://mock.example/v1",
                        "model": "mock-m",
                        "presets": {
                            "p1": ModelPresetConfig(
                                name="P1",
                                model="mock-p1",
                                base_url="https://mock.example/v1",
                                api_key="sk-p1",
                            )
                        },
                    }
                ),
            }
        )
        save_config(cfg, cfg_path)

        def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-inj",
                    "model": "mock-p1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                },
            )

        orig_llm_init = LLMClient.__init__

        def _patched_llm_init(self: Any, *args: Any, **kwargs: Any) -> None:
            from openai import AsyncOpenAI

            hc = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
            created_clients.append(hc)
            kwargs["openai_client"] = AsyncOpenAI(
                api_key="sk-p1",
                base_url="https://mock.example/v1",
                http_client=hc,
            )
            orig_llm_init(self, *args, **kwargs)

        monkeypatch.setattr("spectra.webui.LLMClient.__init__", _patched_llm_init)

        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            model_call_store=injected_store,
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.post(
                "/api/model-presets/p1/test",
                headers={"Origin": "http://localhost"},
            )
            assert resp.status_code == 200
            data = await resp.get_json()
            assert data["ok"] is True

        # Global observer remains None, yet injected_store recorded both test steps!
        assert get_global_model_call_observer() is None
        calls = injected_store.list_calls(scene="preset_test", limit=10)
        assert len(calls) == 2
        assert all(c["trace_id"].startswith("preset_test:p1:") for c in calls)
    finally:
        injected_store.close()
        for hc in created_clients:
            await hc.aclose()
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_p1_1_and_p2_3_cold_start_standalone_webui_sticker_and_kb_scopes(
    tmp_path: Path,
) -> None:
    """Cold-start standalone WebUI registers observer before first request and
    manual sticker/KB edits produce structured sticker:/kb: trace_ids.
    """
    prev_observer = get_global_model_call_observer()
    set_global_model_call_observer(None)
    try:
        cfg_path = tmp_path / "config.json"
        db_path = tmp_path / "cold.db"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={
                "db": cfg.db.model_copy(update={"path": str(db_path)}),
                "stickers": cfg.stickers.model_copy(
                    update={"storage_dir": tmp_path / "stickers"}
                ),
            }
        )
        save_config(cfg, cfg_path)

        app = create_webui_app(WebUIConfig(), config_path=cfg_path)
        async with app.test_app():
            # Immediately after before_serving (cold start, zero requests yet),
            # standalone observer MUST already be registered!
            assert get_global_model_call_observer() is not None
        assert get_global_model_call_observer() is None

        # Verify KnowledgeBase update_entity & verify_entity use kb: scope
        seen_kb: list[tuple[str | None, str | None]] = []

        class _SpyEmbedder:
            def __init__(self) -> None:
                self._config = EmbeddingConfig(
                    model="emb-kb", dimensions=4, api_key="sk-test"
                )

            def resolve_target_model_tag(self, **kwargs: Any) -> str:
                return "emb-kb:4"

            async def embed_one(self, text: str, **kwargs: Any) -> EmbeddingResult:
                import struct

                seen_kb.append((get_current_trace_id(), get_current_session_key()))
                return EmbeddingResult(
                    blob=struct.pack("<4f", 1.0, 0.0, 0.0, 0.0),
                    dimension=4,
                    model_tag="emb-kb:4",
                )

        async with Database(tmp_path / "kb_manual.db") as db:
            kb = KnowledgeBase(
                db,
                KBConfig(enabled=True),
                embedding_client=_SpyEmbedder(),  # type: ignore[arg-type]
            )
            await kb.init()
            ent_id, _ = await kb.upsert_entity(
                scope="group:1001",
                name="测试词",
                card="初始说明",
                basis="manual",
                verified=True,
                now=1_700_000_000,
            )
            assert ent_id > 0
            seen_kb.clear()
            await kb.update_entity(ent_id, card="更新说明", now=1_700_000_010)
            assert len(seen_kb) == 1
            assert seen_kb[0][0] is not None and seen_kb[0][0].startswith("kb:")
            assert seen_kb[0][1] == f"kb:entity:{ent_id}"

            # Clear embedding & verify_entity -> also wrapped in kb: scope
            await db.execute(
                "UPDATE kb_entity SET embedding = NULL, embedding_model = NULL "
                "WHERE id = ?",
                (ent_id,),
            )
            seen_kb.clear()
            await kb.verify_entity(ent_id, now=1_700_000_020)
            assert len(seen_kb) == 1
            assert seen_kb[0][0] is not None and seen_kb[0][0].startswith("kb:")
            assert seen_kb[0][1] == f"kb:entity:{ent_id}"
    finally:
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_p2_6_cancelled_model_call_store_init_does_not_leak_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling a request during ModelCallStore init closes the orphaned store."""
    import asyncio
    import threading

    prev_observer = get_global_model_call_observer()
    set_global_model_call_observer(None)
    started_ev = threading.Event()
    release_ev = threading.Event()
    created_stores: list[ModelCallStore] = []
    orig_mc_store = ModelCallStore

    def _slow_mc_store(db_path: Any, *args: Any, **kwargs: Any) -> ModelCallStore:
        started_ev.set()
        release_ev.wait(timeout=5.0)
        st = orig_mc_store(db_path, *args, **kwargs)
        created_stores.append(st)
        return st

    try:
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(tmp_path / "c.db")})}
        )
        save_config(cfg, cfg_path)

        monkeypatch.setattr("spectra.webui.ModelCallStore", _slow_mc_store)
        app = create_webui_app(WebUIConfig(), config_path=cfg_path)

        # Trigger _get_model_call_store via before_serving startup task and cancel it
        async def _run_startup() -> None:
            for fn in app.before_serving_funcs:
                await fn()

        t = asyncio.create_task(_run_startup())
        assert await asyncio.to_thread(started_ev.wait, 2.0) is True
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

        # Now release the constructor thread; done-callback must close orphan store!
        release_ev.set()
        await asyncio.sleep(0.15)
        await app.config["_close_owned_persona_store"]()
        assert len(created_stores) == 1
        assert created_stores[0]._closed is True
    finally:
        release_ev.set()
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_p2_4_proactive_success_and_abort_trace_linkage(tmp_path: Path) -> None:
    """ProactiveManager writes TraceEntry with identical trace_id on success & abort."""
    from datetime import datetime
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from spectra.config import ProactiveConfig
    from spectra.llm import TokenUsage as LLMTokenUsage
    from spectra.personas import PersonaStore
    from spectra.proactive import ProactiveChatScheduler, ProactiveStateRecord
    from spectra.sessions import SessionStore
    from spectra.trace import TraceEntry

    captured_scopes: list[tuple[str | None, str | None, str | None]] = []
    written_traces: list[TraceEntry] = []

    class _FakeLLM:
        def __init__(self, reply_text: str) -> None:
            self.config = LLMConfig(model="proactive-m")
            self._reply_text = reply_text

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            captured_scopes.append(
                (
                    get_current_trace_id(),
                    get_current_session_key(),
                    get_current_persona_id(),
                )
            )
            return SimpleNamespace(
                content=self._reply_text,
                model="proactive-m",
                steps=1,
                messages=list(args[0]) if args else [],
                usage=LLMTokenUsage(input_other=10, input_cached=0, output=5),
            )

    class _FakeTraceLogger:
        async def write(self, entry: TraceEntry) -> None:
            written_traces.append(entry)

    class _FakeAdapter:
        def __init__(self, *, deliver: bool = True) -> None:
            self._deliver = deliver

        async def send_reply(self, *args: Any, **kwargs: Any) -> Any:
            from spectra.napcat import SendResult

            return SendResult(
                sent_text=self._deliver,
                message_db_id=42 if self._deliver else None,
            )

    async with Database(tmp_path / "proactive.db") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg = AppConfig()
        cfg = cfg.model_copy(update={"proactive": ProactiveConfig(enabled=True)})
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()

        # Case 1: Success path -> trace_id & persona_id match TraceEntry
        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=sess_store,
            persona_store=persona_store,
            llm_client=_FakeLLM("嗨，最近怎么样？"),  # type: ignore[arg-type]
            adapter=_FakeAdapter(deliver=True),  # type: ignore[arg-type]
            trace_logger=_FakeTraceLogger(),  # type: ignore[arg-type]
        )
        await sched.init()
        state = ProactiveStateRecord(
            user_id="10001",
            unanswered_count=0,
            last_user_msg_at=1000,
            last_proactive_at=0,
            next_trigger_at=4000,
            updated_at=1000,
        )
        ok = await sched._trigger_for_user(
            "10001",
            state=state,
            now_ts=5000,
            local_dt=datetime(2026, 12, 25, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai")),
        )
        assert ok is True
        assert len(captured_scopes) == 1
        assert len(written_traces) == 1
        assert captured_scopes[0][0] == written_traces[0].trace_id
        assert captured_scopes[0][1] == "private:10001"
        assert captured_scopes[0][2] == written_traces[0].persona_id
        assert written_traces[0].reply_sent is True

        # Case 2: Abort path (delivery failure) still writes TraceEntry
        captured_scopes.clear()
        written_traces.clear()
        sched_abort = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=sess_store,
            persona_store=persona_store,
            llm_client=_FakeLLM("还在吗？"),  # type: ignore[arg-type]
            adapter=_FakeAdapter(deliver=False),  # type: ignore[arg-type]
            trace_logger=_FakeTraceLogger(),  # type: ignore[arg-type]
        )
        await sched_abort.init()
        ok2 = await sched_abort._trigger_for_user(
            "10001",
            state=state,
            now_ts=6000,
            local_dt=datetime(2026, 12, 25, 13, 0, tzinfo=ZoneInfo("Asia/Shanghai")),
        )
        assert ok2 is False
        assert len(captured_scopes) == 1
        assert len(written_traces) == 1
        assert captured_scopes[0][0] == written_traces[0].trace_id
        assert written_traces[0].reply_sent is False
        assert written_traces[0].error == "adapter_delivery_failed"


@pytest.mark.asyncio
async def test_p2_4_owner_notify_success_and_empty_abort_trace_linkage(
    tmp_path: Path,
) -> None:
    """_run_owner_notify_turn links trace_id on both success & empty abort."""
    from types import SimpleNamespace

    from spectra.bot import SpectraBot
    from spectra.llm import TokenUsage as LLMTokenUsage
    from spectra.owner_channel import OwnerDeliveryResult
    from spectra.trace import TraceEntry

    captured_tids: list[str | None] = []
    written_traces: list[TraceEntry] = []

    class _FakeLLM:
        def __init__(self, reply_text: str) -> None:
            self.config = LLMConfig(model="owner-m")
            self._reply_text = reply_text

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            captured_tids.append(get_current_trace_id())
            return SimpleNamespace(
                content=self._reply_text,
                model="owner-m",
                steps=1,
                messages=list(args[0]) if args else [],
                usage=LLMTokenUsage(input_other=8, input_cached=0, output=4),
            )

    class _FakeTraceLogger:
        async def write(self, entry: TraceEntry) -> None:
            written_traces.append(entry)

    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "db": cfg.db.model_copy(update={"path": str(tmp_path / "owner_notify.db")}),
            "access": cfg.access.model_copy(update={"owner_qq": "90001"}),
        }
    )
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM("主人，任务完成啦！"),  # type: ignore[arg-type]
        disable_background_schedulers=True,
    )
    await bot.start()
    try:
        bot._trace_logger = _FakeTraceLogger()  # type: ignore[assignment]
        bot._owner_channel.send_direct = AsyncMock(  # type: ignore[method-assign]
            return_value=OwnerDeliveryResult(
                ok=True,
                transport="qq_private",
                message_db_id=77,
                dry_run=False,
            )
        )
        # 1) Success path
        res = await bot._run_owner_notify_turn(
            "daily_report",
            "提醒主人查看日报",
            "notification",
            {"priority": "normal"},
        )
        assert res.ok is True
        assert len(captured_tids) == 1
        assert len(written_traces) == 1
        assert captured_tids[0] == written_traces[0].trace_id
        assert written_traces[0].reply_sent is True

        # 2) Empty-reply abort path -> MUST still write TraceEntry with same trace_id
        captured_tids.clear()
        written_traces.clear()
        bot._llm_client = _FakeLLM("   ")  # type: ignore[assignment]
        res2 = await bot._run_owner_notify_turn(
            "daily_report",
            "提醒主人查看日报",
            "notification",
            {"priority": "normal"},
        )
        assert res2.ok is False
        assert len(captured_tids) == 1
        assert len(written_traces) == 1
        assert captured_tids[0] == written_traces[0].trace_id
        assert written_traces[0].reply_sent is False
        assert written_traces[0].error == "empty agent reply for owner notify"
    finally:
        await bot.close()


# ---------------------------------------------------------------------------
# 9. Codex Round 2 Regressions: P1-1, P2-1, P2-2, P2-3, P2-4
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_p1_1_injected_store_records_even_with_unrelated_global_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When an unrelated global observer is active, injected model_call_store
    still receives events via local sink without clobbering the global observer.
    """
    prev_observer = get_global_model_call_observer()
    unrelated_events: list[ModelCallEvent] = []

    def _unrelated_observer(ev: ModelCallEvent) -> None:
        unrelated_events.append(ev)

    set_global_model_call_observer(_unrelated_observer)
    created_clients: list[httpx.AsyncClient] = []
    injected_store = ModelCallStore(tmp_path / "injected_r2.db")
    try:
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={
                "db": cfg.db.model_copy(update={"path": str(tmp_path / "app.db")}),
                "llm": cfg.llm.model_copy(
                    update={
                        "api_key": "sk-test",
                        "base_url": "https://mock.example/v1",
                        "model": "mock-m",
                        "presets": {
                            "p1": ModelPresetConfig(
                                name="P1",
                                model="mock-p1",
                                base_url="https://mock.example/v1",
                                api_key="sk-p1",
                            )
                        },
                    }
                ),
            }
        )
        save_config(cfg, cfg_path)

        def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-r2",
                    "model": "mock-p1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 6, "completion_tokens": 2},
                },
            )

        orig_llm_init = LLMClient.__init__

        def _patched_llm_init(self: Any, *args: Any, **kwargs: Any) -> None:
            from openai import AsyncOpenAI

            hc = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
            created_clients.append(hc)
            kwargs["openai_client"] = AsyncOpenAI(
                api_key="sk-p1",
                base_url="https://mock.example/v1",
                http_client=hc,
            )
            orig_llm_init(self, *args, **kwargs)

        monkeypatch.setattr("spectra.webui.LLMClient.__init__", _patched_llm_init)

        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            model_call_store=injected_store,
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.post(
                "/api/model-presets/p1/test",
                headers={"Origin": "http://localhost"},
            )
            assert resp.status_code == 200
            assert (await resp.get_json())["ok"] is True

        # Unrelated global observer preserved AND injected store recorded both steps!
        assert get_global_model_call_observer() is _unrelated_observer
        assert len(unrelated_events) == 2
        calls = injected_store.list_calls(scene="preset_test", limit=10)
        assert len(calls) == 2
        assert all(c["trace_id"].startswith("preset_test:p1:") for c in calls)
    finally:
        injected_store.close()
        for hc in created_clients:
            await hc.aclose()
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_r2_p2_1_bot_start_stop_restores_external_observer(
    tmp_path: Path,
) -> None:
    """external observer -> Bot start -> Bot close restores external observer."""
    from spectra.bot import SpectraBot

    prev = get_global_model_call_observer()
    ext_cb = lambda ev: None  # noqa: E731
    set_global_model_call_observer(ext_cb)
    try:
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(tmp_path / "b.db")})}
        )
        bot = SpectraBot(cfg, disable_background_schedulers=True)
        await bot.start()
        try:
            assert get_global_model_call_observer() is not ext_cb
        finally:
            await bot.close()
        assert get_global_model_call_observer() is ext_cb
    finally:
        set_global_model_call_observer(prev)


@pytest.mark.asyncio
async def test_r2_p2_2_cancelled_first_waiter_then_retry_gets_live_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First waiter cancelled mid-init, second waiter retries -> gets live store."""
    import asyncio
    import threading

    prev_observer = get_global_model_call_observer()
    set_global_model_call_observer(None)
    started_ev = threading.Event()
    release_ev = threading.Event()
    orig_mc_store = ModelCallStore

    def _slow_mc_store(db_path: Any, *args: Any, **kwargs: Any) -> ModelCallStore:
        started_ev.set()
        release_ev.wait(timeout=5.0)
        return orig_mc_store(db_path, *args, **kwargs)

    try:
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(tmp_path / "r2.db")})}
        )
        save_config(cfg, cfg_path)

        monkeypatch.setattr("spectra.webui.ModelCallStore", _slow_mc_store)
        app = create_webui_app(WebUIConfig(), config_path=cfg_path)

        async def _trigger_init() -> None:
            for fn in app.before_serving_funcs:
                await fn()

        # First waiter starts and gets cancelled mid-init
        t1 = asyncio.create_task(_trigger_init())
        assert await asyncio.to_thread(started_ev.wait, 2.0) is True
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # Second waiter retries before constructor finishes
        t2 = asyncio.create_task(_trigger_init())
        await asyncio.sleep(0.02)
        release_ev.set()
        await t2

        # Registered observer must point to a LIVE, unclosed store!
        obs = get_global_model_call_observer()
        assert obs is not None
        row_id = obs(_ev(scene="preset_test", trace_id="preset_test:p1:abcd1234"))
        assert isinstance(row_id, int) and row_id > 0

        await app.config["_close_owned_persona_store"]()
        assert get_global_model_call_observer() is None
    finally:
        release_ev.set()
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_r2_p2_3_exception_paths_close_traces_in_proactive_and_owner_notify(
    tmp_path: Path,
) -> None:
    """Exceptions during LLM or delivery still write TraceEntry with same trace_id."""
    from datetime import datetime
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from spectra.bot import SpectraBot
    from spectra.config import ProactiveConfig
    from spectra.llm import TokenUsage as LLMTokenUsage
    from spectra.personas import PersonaStore
    from spectra.proactive import ProactiveChatScheduler, ProactiveStateRecord
    from spectra.sessions import SessionStore
    from spectra.trace import TraceEntry

    # 1) Proactive: NapCat send_reply raises RuntimeError
    pro_tids: list[str | None] = []
    pro_traces: list[TraceEntry] = []

    class _ProLLM:
        config = LLMConfig(model="pro-m")

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            pro_tids.append(get_current_trace_id())
            return SimpleNamespace(
                content="嗨！",
                model="pro-m",
                steps=1,
                messages=list(args[0]) if args else [],
                usage=LLMTokenUsage(input_other=5, input_cached=0, output=2),
            )

    class _ExplodingAdapter:
        async def send_reply(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("napcat connection reset")

    class _CaptureLogger:
        def __init__(self, bucket: list[TraceEntry]) -> None:
            self._bucket = bucket

        async def write(self, entry: TraceEntry) -> None:
            self._bucket.append(entry)

    async with Database(tmp_path / "pro_err.db") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg = AppConfig()
        cfg = cfg.model_copy(update={"proactive": ProactiveConfig(enabled=True)})
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=sess_store,
            persona_store=persona_store,
            llm_client=_ProLLM(),  # type: ignore[arg-type]
            adapter=_ExplodingAdapter(),  # type: ignore[arg-type]
            trace_logger=_CaptureLogger(pro_traces),  # type: ignore[arg-type]
        )
        await sched.init()
        st = ProactiveStateRecord(
            user_id="10001",
            unanswered_count=0,
            last_user_msg_at=1000,
            last_proactive_at=0,
            next_trigger_at=4000,
            updated_at=1000,
        )
        with pytest.raises(RuntimeError, match="napcat connection reset"):
            await sched._trigger_for_user(
                "10001",
                state=st,
                now_ts=5000,
                local_dt=datetime(
                    2026, 12, 25, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai")
                ),
            )
        assert len(pro_tids) == 1 and len(pro_traces) == 1
        assert pro_tids[0] == pro_traces[0].trace_id
        assert pro_traces[0].reply_sent is False
        assert "napcat connection reset" in pro_traces[0].error

    # 2) Owner notify: LLM raises HTTP 401 error
    own_tids: list[str | None] = []
    own_traces: list[TraceEntry] = []

    class _FailLLM:
        config = LLMConfig(model="owner-m")

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            own_tids.append(get_current_trace_id())
            raise RuntimeError("HTTP 401 unauthorized")

    bot_cfg = AppConfig()
    bot_cfg = bot_cfg.model_copy(
        update={
            "db": bot_cfg.db.model_copy(update={"path": str(tmp_path / "own_err.db")}),
            "access": bot_cfg.access.model_copy(update={"owner_qq": "90001"}),
        }
    )
    bot = SpectraBot(
        bot_cfg,
        llm_client=_FailLLM(),  # type: ignore[arg-type]
        disable_background_schedulers=True,
    )
    await bot.start()
    try:
        bot._trace_logger = _CaptureLogger(own_traces)  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="HTTP 401"):
            await bot._run_owner_notify_turn(
                "daily_report",
                "日报",
                "notification",
                {"priority": "normal"},
            )
        assert len(own_tids) == 1 and len(own_traces) == 1
        assert own_tids[0] == own_traces[0].trace_id
        assert own_traces[0].reply_sent is False
        assert "HTTP 401" in own_traces[0].error
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_r2_p2_4_manual_webui_route_preserves_parent_trace_scope(
    tmp_path: Path,
) -> None:
    """POST /api/kb/entities preserves parent trace_id/session_key when present."""
    seen: list[tuple[str | None, str | None]] = []

    class _SpyEmb:
        def __init__(self) -> None:
            self._config = EmbeddingConfig(
                model="emb-kb", dimensions=4, api_key="sk-test"
            )

        def resolve_target_model_tag(self, **kwargs: Any) -> str:
            return "emb-kb:4"

        async def embed_one(self, text: str, **kwargs: Any) -> EmbeddingResult:
            import struct

            seen.append((get_current_trace_id(), get_current_session_key()))
            return EmbeddingResult(
                blob=struct.pack("<4f", 1.0, 0.0, 0.0, 0.0),
                dimension=4,
                model_tag="emb-kb:4",
            )

    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "kb_parent.db"
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={"db": cfg.db.model_copy(update={"path": str(db_path)})}
    )
    save_config(cfg, cfg_path)

    async with Database(db_path) as db:
        kb = KnowledgeBase(
            db,
            KBConfig(enabled=True),
            embedding_client=_SpyEmb(),  # type: ignore[arg-type]
        )
        await kb.init()
        mc_store = ModelCallStore(tmp_path / "mc_parent.db")
        try:
            app = create_webui_app(
                WebUIConfig(),
                config_path=cfg_path,
                kb_store=kb,
                model_call_store=mc_store,
            )
            async with app.test_app() as test_app:
                client = test_app.test_client()
                with model_call_scope(trace_id="parent-tr-99", session_key="group:99"):
                    resp = await client.post(
                        "/api/kb/entities",
                        headers={"Origin": "http://localhost"},
                        json={
                            "scope": "group:1001",
                            "name": "新词条",
                            "card": "新卡片内容",
                            "verified": True,
                        },
                    )
                    assert resp.status_code in (200, 201)
            assert len(seen) == 1
            assert seen[0] == ("parent-tr-99", "group:99")
        finally:
            mc_store.close()


# ---------------------------------------------------------------------------
# 10. Codex Round 3 Regressions: P1-1, P1-2, P2-1, P2-2, P2-3, P2-4
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_p1_1_dispatch_time_dedup_nested_and_mid_request_swap(
    tmp_path: Path,
) -> None:
    """emit_model_call deduplicates equivalent sinks across nested scopes & swaps."""
    from spectra.model_transport import emit_model_call

    prev = get_global_model_call_observer()
    store_a = ModelCallStore(tmp_path / "a.db")
    store_b = ModelCallStore(tmp_path / "b.db")
    try:
        # 1) Nested scopes binding the same store.record + global observer = store_a
        set_global_model_call_observer(store_a.record)
        with model_call_scope(sink=store_a.record):
            with model_call_scope(sink=store_a.record):
                await emit_model_call(
                    _ev(scene="preset_test", trace_id="preset_test:1")
                )
                # 2) Mid-request swap global observer to store_b
                set_global_model_call_observer(store_b.record)
                await emit_model_call(
                    _ev(scene="preset_test", trace_id="preset_test:2")
                )
                # 3) Swap global observer back to store_a
                set_global_model_call_observer(store_a.record)
                await emit_model_call(
                    _ev(scene="preset_test", trace_id="preset_test:3")
                )

        assert len(store_a.list_calls(scene="preset_test", limit=10)) == 3
        assert len(store_b.list_calls(scene="preset_test", limit=10)) == 1
    finally:
        set_global_model_call_observer(prev)
        store_a.close()
        store_b.close()


@pytest.mark.asyncio
async def test_r3_p1_2_non_sk_and_bearer_secrets_sanitized_in_traces_and_payloads(
    tmp_path: Path,
) -> None:
    """Non-sk keys (AQ.xxx) and Bearer tokens never leak into TraceEntry or payload."""
    from types import SimpleNamespace

    from spectra.bot import SpectraBot
    from spectra.llm import TokenUsage as LLMTokenUsage
    from spectra.owner_channel import OwnerDeliveryResult
    from spectra.trace import TraceEntry, TracePayloadStore

    aq_secret = "AQ.non_sk_secret_token_987654"
    bearer_secret = "my_raw_bearer_jwt_55555"
    written_traces: list[TraceEntry] = []

    class _LeakLLM:
        config = LLMConfig(model="owner-m", api_key=aq_secret)

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(
                content="通知内容",
                model="owner-m",
                steps=1,
                messages=list(args[0]) if args else [],
                usage=LLMTokenUsage(input_other=5, input_cached=0, output=2),
            )

    class _CaptureLogger:
        async def write(self, entry: TraceEntry) -> None:
            written_traces.append(entry)

    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "db": cfg.db.model_copy(update={"path": str(tmp_path / "sec.db")}),
            "access": cfg.access.model_copy(update={"owner_qq": "90001"}),
            "llm": cfg.llm.model_copy(update={"api_key": aq_secret}),
            "trace": cfg.trace.model_copy(update={"capture_payloads": True}),
        }
    )
    bot = SpectraBot(
        cfg,
        llm_client=_LeakLLM(),  # type: ignore[arg-type]
        disable_background_schedulers=True,
    )
    await bot.start()
    try:
        bot._trace_logger = _CaptureLogger()  # type: ignore[assignment]
        bot._owner_channel.send_direct = AsyncMock(  # type: ignore[method-assign]
            return_value=OwnerDeliveryResult(
                ok=False,
                transport="qq_private",
                error=(
                    f"auth failed key={aq_secret} Authorization: Bearer {bearer_secret}"
                ),
                dry_run=False,
            )
        )
        await bot._run_owner_notify_turn(
            "daily_report", "日报", "notification", {"priority": "normal"}
        )
        assert len(written_traces) == 1
        assert aq_secret not in written_traces[0].error
        assert bearer_secret not in written_traces[0].error

        assert isinstance(bot._trace_payload_store, TracePayloadStore)
        payload = await bot._trace_payload_store.get_payload(written_traces[0].trace_id)
        assert payload is not None
        serialized = json.dumps(payload, ensure_ascii=False)
        assert aq_secret not in serialized
        assert bearer_secret not in serialized
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_r3_p2_1_cancel_then_wait_complete_then_retry_reuses_single_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel -> wait finish -> retry reuses completed store (1 store total)."""
    import asyncio
    import threading

    prev_observer = get_global_model_call_observer()
    set_global_model_call_observer(None)
    started_ev = threading.Event()
    release_ev = threading.Event()
    constructed: list[ModelCallStore] = []
    orig_mc_store = ModelCallStore

    def _slow_mc_store(db_path: Any, *args: Any, **kwargs: Any) -> ModelCallStore:
        started_ev.set()
        release_ev.wait(timeout=5.0)
        st = orig_mc_store(db_path, *args, **kwargs)
        constructed.append(st)
        return st

    try:
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(tmp_path / "r3.db")})}
        )
        save_config(cfg, cfg_path)

        monkeypatch.setattr("spectra.webui.ModelCallStore", _slow_mc_store)
        app = create_webui_app(WebUIConfig(), config_path=cfg_path)

        async def _trigger_init() -> None:
            for fn in app.before_serving_funcs:
                await fn()

        t1 = asyncio.create_task(_trigger_init())
        assert await asyncio.to_thread(started_ev.wait, 2.0) is True
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # Let background constructor finish BEFORE second waiter retries
        release_ev.set()
        await asyncio.sleep(0.15)
        assert len(constructed) == 1

        # Second waiter must reuse constructed[0], NOT construct a 2nd store!
        await _trigger_init()
        assert len(constructed) == 1
        assert constructed[0]._closed is False

        await app.config["_close_owned_persona_store"]()
        assert constructed[0]._closed is True
    finally:
        release_ev.set()
        set_global_model_call_observer(prev_observer)


@pytest.mark.asyncio
async def test_r3_p2_2_temp_swap_and_restore_token_observer_keeps_external_base(
    tmp_path: Path,
) -> None:
    """external -> Bot start -> temp swap/restore -> Bot close restores external."""
    from spectra.bot import SpectraBot

    prev = get_global_model_call_observer()
    ext_cb = lambda ev: None  # noqa: E731
    temp_cb = lambda ev: None  # noqa: E731
    set_global_model_call_observer(ext_cb)
    try:
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={"db": cfg.db.model_copy(update={"path": str(tmp_path / "b2.db")})}
        )
        bot = SpectraBot(cfg, disable_background_schedulers=True)
        await bot.start()
        try:
            bot_obs = get_global_model_call_observer()
            assert bot_obs is not None and bot_obs is not ext_cb
            # Temporarily swap to temp_cb then restore bot_obs
            set_global_model_call_observer(temp_cb)
            set_global_model_call_observer(bot_obs)
        finally:
            await bot.close()
        # Must restore ext_cb (not bot_obs)!
        assert get_global_model_call_observer() is ext_cb
    finally:
        set_global_model_call_observer(prev)


@pytest.mark.asyncio
async def test_r3_p2_3_proactive_exception_after_send_preserves_reply_sent_and_db_id(
    tmp_path: Path,
) -> None:
    """Exception after send_reply preserves reply_sent=True and reply_db_id."""
    from datetime import datetime
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from spectra.config import ProactiveConfig
    from spectra.llm import TokenUsage as LLMTokenUsage
    from spectra.napcat import SendResult
    from spectra.personas import PersonaStore
    from spectra.proactive import ProactiveChatScheduler, ProactiveStateRecord
    from spectra.sessions import SessionStore
    from spectra.trace import TraceEntry

    traces: list[TraceEntry] = []

    class _ProLLM:
        config = LLMConfig(model="pro-m")

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(
                content="发完之后写库异常测试",
                model="pro-m",
                steps=1,
                messages=list(args[0]) if args else [],
                usage=LLMTokenUsage(input_other=5, input_cached=0, output=2),
            )

    class _OkAdapter:
        async def send_reply(self, *args: Any, **kwargs: Any) -> Any:
            return SendResult(sent_text=True, message_db_id=88)

    class _CaptureLogger:
        async def write(self, entry: TraceEntry) -> None:
            traces.append(entry)

    async with Database(tmp_path / "pro_partial.db") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg = AppConfig()
        cfg = cfg.model_copy(update={"proactive": ProactiveConfig(enabled=True)})
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        sess_store.record_proactive_turn = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("db locked after send")
        )
        persona_store = PersonaStore(db)
        await persona_store.init()
        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=sess_store,
            persona_store=persona_store,
            llm_client=_ProLLM(),  # type: ignore[arg-type]
            adapter=_OkAdapter(),  # type: ignore[arg-type]
            trace_logger=_CaptureLogger(),  # type: ignore[arg-type]
        )
        await sched.init()
        st = ProactiveStateRecord(
            user_id="10001",
            unanswered_count=0,
            last_user_msg_at=1000,
            last_proactive_at=0,
            next_trigger_at=4000,
            updated_at=1000,
        )
        with pytest.raises(RuntimeError, match="db locked after send"):
            await sched._trigger_for_user(
                "10001",
                state=st,
                now_ts=5000,
                local_dt=datetime(
                    2026, 12, 25, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai")
                ),
            )
        assert len(traces) == 1
        assert traces[0].reply_sent is True
        assert traces[0].reply_db_id == 88
        assert "db locked after send" in traces[0].error


@pytest.mark.asyncio
async def test_r3_p2_4_sticker_import_failure_does_not_wedge_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If ModelCallStore init fails during /api/stickers/import, running stays False."""
    prev = get_global_model_call_observer()
    set_global_model_call_observer(None)
    try:
        pack_dir = tmp_path / "pack"
        pack_dir.mkdir()
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg = cfg.model_copy(
            update={
                "db": cfg.db.model_copy(update={"path": str(tmp_path / "imp.db")}),
                "stickers": cfg.stickers.model_copy(
                    update={"storage_dir": tmp_path / "stickers"}
                ),
            }
        )
        save_config(cfg, cfg_path)

        monkeypatch.setattr(
            "spectra.webui.ModelCallStore",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("init boom")),
        )
        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            allowed_import_roots=[tmp_path],
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp1 = await client.post(
                "/api/stickers/import-pack",
                headers={"Origin": "http://localhost"},
                json={"pack_dir": str(pack_dir)},
            )
            assert resp1.status_code == 500
            # Must NOT be wedged at 409 on subsequent call!
            resp2 = await client.post(
                "/api/stickers/import-pack",
                headers={"Origin": "http://localhost"},
                json={"pack_dir": str(pack_dir)},
            )
            assert resp2.status_code != 409
    finally:
        set_global_model_call_observer(prev)
