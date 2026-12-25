"""Tests for PR #123: Sticker AI Editor UX, keyboard safety, speed, client reuse,
controlled batch concurrency, default vision toggle, and inline batch editing.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from spectra import __main__ as spectra_main
from spectra.config import (
    AppConfig,
    LLMConfig,
    StickerConfig,
    VisionConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.llm import LLMClient, LLMResponse
from spectra.model_transport import (
    get_current_trace_id,
    model_call_scope,
)
from spectra.sticker_ai_editor import StickerAIEditor, StickerAIEditorError
from spectra.stickers import StickerStore
from spectra.usage import UsageStore
from spectra.vision import ImageCaptioner
from spectra.webui import create_webui_app


def _make_png_bytes(seed: int = 1) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=(0, 0, 0))
    px = img.load()
    assert px is not None
    digest = hashlib.sha256(f"sticker-seed-{seed}".encode()).digest()
    for gy in range(8):
        for gx in range(8):
            bit = (digest[(gy * 8 + gx) // 8] >> ((gy * 8 + gx) % 8)) & 1
            r = 230 if bit else 20
            g = (seed * 37 + gx * 19) % 256
            b = (seed * 73 + gy * 29) % 256
            for dy in range(4):
                for dx in range(4):
                    px[gx * 4 + dx, gy * 4 + dy] = (r, g, b)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_fake_openai(
    *,
    content_fn: Any,
    recorded_kwargs: list[dict[str, Any]],
    closed_flag: list[bool] | None = None,
) -> Any:
    async def _create(**kw: Any) -> Any:
        recorded_kwargs.append(dict(kw))
        content = content_fn(kw)
        return SimpleNamespace(
            model=kw.get("model", "fake-llm"),
            usage=SimpleNamespace(
                prompt_tokens=12, completion_tokens=8, total_tokens=20
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content, tool_calls=None, reasoning_content=None
                    ),
                    finish_reason="stop",
                )
            ],
            model_dump=lambda mode="json": {
                "model": kw.get("model", "fake-llm"),
                "choices": [],
            },
        )

    async def _close() -> None:
        if closed_flag is not None:
            closed_flag.append(True)

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        base_url="https://fake.local/v1/",
        close=_close,
    )


# ---------------------------------------------------------------------------
# 1. reasoning_effort_override="none" & Vision default免思考
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_preview_passes_reasoning_effort_none_overriding_medium(
    tmp_path: Path,
) -> None:
    """Even when global LLMConfig.default_effort='medium', sticker AI forces 'none'."""
    recorded: list[dict[str, Any]] = []
    async with Database(tmp_path / "effort.db") as db:
        store = StickerStore(
            db, StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes(1), description="原描述", use_vlm=False
        )
        assert rec is not None

        fake_oai = _make_fake_openai(
            content_fn=lambda _kw: json.dumps(
                {
                    "items": [
                        {
                            "id": rec.id,
                            "patch": {"description": "新描述"},
                            "reason": "按指令修正",
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            recorded_kwargs=recorded,
        )
        llm = LLMClient(
            LLMConfig(
                api_key="test-key",
                base_url="https://fake.local/v1",
                model="test-model",
                default_effort="medium",
            ),
            openai_client=fake_oai,
        )
        try:
            editor = StickerAIEditor(store, llm_client=llm)
            res = await editor.preview_edits(
                ids=[rec.id], instruction="改为新描述", vision=False
            )
            assert len(res.items) == 1
            assert res.items[0].patch == {"description": "新描述"}
            assert len(recorded) == 1
            assert recorded[0].get("reasoning_effort") == "none"
        finally:
            await llm.close()


@pytest.mark.asyncio
async def test_text_preview_compatible_with_minimal_stub_llm_without_override_param(
    tmp_path: Path,
) -> None:
    """Custom test stubs without reasoning_effort_override/**kwargs still work."""

    class _MinimalStubLLM:
        def __init__(self, sid: int) -> None:
            self._sid = sid
            self._config = SimpleNamespace(api_key="k")
            self.called = False

        async def complete(
            self,
            messages: list[dict[str, Any]],
            *,
            scene: str = "",
            role_label: str = "",
            temperature: float | None = None,
        ) -> LLMResponse:
            _ = (messages, scene, role_label, temperature)
            self.called = True
            return LLMResponse(
                content=json.dumps(
                    {"items": [{"id": self._sid, "patch": {}, "reason": ""}]}
                ),
                model="stub",
            )

    async with Database(tmp_path / "stub.db") as db:
        store = StickerStore(
            db, StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes(2), description="测试", use_vlm=False
        )
        assert rec is not None
        stub = _MinimalStubLLM(rec.id)
        editor = StickerAIEditor(store, llm_client=stub)  # type: ignore[arg-type]
        res = await editor.preview_edits(ids=[rec.id], instruction="检查", vision=False)
        assert stub.called is True
        assert len(res.items) == 1
        assert res.items[0].unchanged is True


def test_vision_config_defaults_to_none_reasoning_effort() -> None:
    assert VisionConfig().reasoning_effort == "none"


# ---------------------------------------------------------------------------
# 2. Controlled multi-batch concurrency, order preservation, isolation & contextvars
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_preview_edits_batched_concurrency_order_isolation_and_contextvars(
    tmp_path: Path,
) -> None:
    """46 stickers split into 3 batches (16+16+14):
    - Concurrency is bounded by max_concurrency=2
    - Out-of-order batch completions still preserve exact input ID order
    - One failing batch is isolated into per-ID errors without losing other batches
    - contextvars trace_id is faithfully inherited across concurrent tasks
    """
    async with Database(tmp_path / "batch46.db") as db:
        store = StickerStore(
            db, StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        )
        await store.init()
        ids: list[int] = []
        for idx in range(1, 47):
            rec, _ = await store.add_sticker_bytes(
                _make_png_bytes(idx + 10),
                description=f"旧描述-{idx}",
                use_vlm=False,
            )
            assert rec is not None
            ids.append(rec.id)

        active = 0
        peak_active = 0
        observed_traces: list[str] = []
        batch_call_idx = 0

        class _ConcurrentFakeLLM:
            def __init__(self) -> None:
                self._config = SimpleNamespace(api_key="k")
                self.efforts: list[str | None] = []

            async def complete(
                self,
                messages: list[dict[str, Any]],
                *,
                scene: str = "",
                role_label: str = "",
                temperature: float | None = None,
                reasoning_effort_override: str | None = None,
            ) -> LLMResponse:
                nonlocal active, peak_active, batch_call_idx
                _ = (scene, role_label, temperature)
                self.efforts.append(reasoning_effort_override)
                observed_traces.append(get_current_trace_id() or "")
                my_idx = batch_call_idx
                batch_call_idx += 1

                active += 1
                peak_active = max(peak_active, active)
                try:
                    # Make batch 0 slower than batch 1/2 to verify order preservation
                    if my_idx == 0:
                        await asyncio.sleep(0.06)
                    else:
                        await asyncio.sleep(0.01)

                    user_text = messages[1]["content"]
                    payload_json = json.loads(user_text[user_text.find("{") :])
                    sticker_entries = payload_json["stickers"]
                    out_items = [
                        {
                            "id": s["id"],
                            "patch": {"description": f"新描述-{s['id']}"},
                            "reason": "批量改写",
                        }
                        for s in sticker_entries
                    ]
                    return LLMResponse(
                        content=json.dumps({"items": out_items}, ensure_ascii=False),
                        model="fake-llm",
                    )
                finally:
                    active -= 1

        llm = _ConcurrentFakeLLM()
        editor = StickerAIEditor(store, llm_client=llm, max_concurrency=2)  # type: ignore[arg-type]

        with model_call_scope(trace_id="sticker_ai:batch46", session_key="stickers:ai"):
            res = await editor.preview_edits_batched(
                ids=ids,
                instruction="统一改为新描述",
                vision=False,
            )

        assert peak_active == 2
        assert len(res.items) == 46
        assert [it.id for it in res.items] == ids
        assert res.errors == []
        assert observed_traces == [
            "sticker_ai:batch46",
            "sticker_ai:batch46",
            "sticker_ai:batch46",
        ]
        assert llm.efforts == ["none", "none", "none"]

        # Now test per-batch exception isolation (batch 1 raises -> batch 0 & 2 succeed)
        fail_call = 0

        class _PartialFailLLM:
            def __init__(self) -> None:
                self._config = SimpleNamespace(api_key="k")

            async def complete(
                self, messages: list[dict[str, Any]], **_kw: Any
            ) -> LLMResponse:
                nonlocal fail_call
                idx = fail_call
                fail_call += 1
                if idx == 1:
                    raise RuntimeError("transient gateway 502")
                user_text = messages[1]["content"]
                payload_json = json.loads(user_text[user_text.find("{") :])
                return LLMResponse(
                    content=json.dumps(
                        {
                            "items": [
                                {
                                    "id": s["id"],
                                    "patch": {"description": f"ok-{s['id']}"},
                                    "reason": "ok",
                                }
                                for s in payload_json["stickers"]
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    model="fake-llm",
                )

        editor2 = StickerAIEditor(
            store,
            llm_client=_PartialFailLLM(),  # type: ignore[arg-type]
            max_concurrency=2,
        )
        res2 = await editor2.preview_edits_batched(
            ids=ids, instruction="测试异常隔离", vision=False
        )
        assert len(res2.items) == 30  # 16 + 14
        assert len(res2.errors) == 16
        assert [it.id for it in res2.items] == ids[:16] + ids[32:]
        assert {e.id for e in res2.errors} == set(ids[16:32])


@pytest.mark.asyncio
async def test_preview_edits_batched_partial_503_preserves_all_ids_and_all_503_raises(
    tmp_path: Path,
) -> None:
    """P1-4 regression: partial 503 never silently drops IDs; all-503 raises."""
    async with Database(tmp_path / "p1_4_503.db") as db:
        store = StickerStore(
            db, StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        )
        await store.init()
        ids: list[int] = []
        for idx in range(1, 33):  # 2 batches of 16
            rec, _ = await store.add_sticker_bytes(
                _make_png_bytes(idx + 200),
                description=f"图-{idx}",
                use_vlm=False,
            )
            assert rec is not None
            ids.append(rec.id)

        class _Partial503Editor(StickerAIEditor):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._call_no = 0

            async def preview_edits(
                self,
                *,
                ids: Any,
                instruction: str,
                vision: bool = False,
                previous_patches: Any = None,
                followup_instruction: str | None = None,
            ) -> Any:
                call_idx = self._call_no
                self._call_no += 1
                if call_idx == 1:
                    raise StickerAIEditorError("临时过载 503", status_code=503)
                return await super().preview_edits(
                    ids=ids,
                    instruction=instruction,
                    vision=vision,
                    previous_patches=previous_patches,
                    followup_instruction=followup_instruction,
                )

        class _OkLLM:
            def __init__(self) -> None:
                self._config = SimpleNamespace(api_key="k")

            async def complete(
                self, messages: list[dict[str, Any]], **_kw: Any
            ) -> LLMResponse:
                user_text = messages[1]["content"]
                payload_json = json.loads(user_text[user_text.find("{") :])
                return LLMResponse(
                    content=json.dumps(
                        {
                            "items": [
                                {
                                    "id": s["id"],
                                    "patch": {"description": f"已改-{s['id']}"},
                                    "reason": "ok",
                                }
                                for s in payload_json["stickers"]
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    model="fake-llm",
                )

        editor = _Partial503Editor(
            store,
            llm_client=_OkLLM(),  # type: ignore[arg-type]
            max_concurrency=2,
        )
        res = await editor.preview_edits_batched(
            ids=ids, instruction="测试部分503", vision=False
        )
        assert len(res.items) == 16
        assert len(res.errors) == 16
        assert len(res.items) + len(res.errors) == len(ids)
        assert {it.id for it in res.items} | {e.id for e in res.errors} == set(ids)

        # When ALL batches fail with 503 (e.g. missing LLM), still raises 503!
        editor_no_llm = StickerAIEditor(store, llm_client=None, max_concurrency=2)
        with pytest.raises(StickerAIEditorError) as exc_info:
            await editor_no_llm.preview_edits_batched(
                ids=ids, instruction="全部503", vision=False
            )
        assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_vision_preview_honors_max_concurrency_3(tmp_path: Path) -> None:
    """Vision preview semaphore honors max_concurrency=3 instead of clamping to 2."""
    async with Database(tmp_path / "vis3.db") as db:
        storage_dir = tmp_path / "stickers"
        store = StickerStore(db, StickerConfig(enabled=True, storage_dir=storage_dir))
        await store.init()
        ids: list[int] = []
        for idx in range(3):
            rec, _ = await store.add_sticker_bytes(
                _make_png_bytes(idx + 50), description=f"图{idx}", use_vlm=False
            )
            assert rec is not None
            ids.append(rec.id)

        active = 0
        peak = 0
        gate = asyncio.Event()

        class _ConcurrentCaptioner:
            def __init__(self) -> None:
                self._config = VisionConfig(enabled=True, api_key="vk")

            async def analyze_image_bytes(
                self,
                raw_bytes: bytes,
                *,
                prompt: str,
                include_montage_note: bool = True,
                scene: str = "vision_sticker",
            ) -> str | None:
                nonlocal active, peak
                _ = (raw_bytes, prompt, include_montage_note, scene)
                active += 1
                peak = max(peak, active)
                if peak == 3:
                    gate.set()
                try:
                    await asyncio.wait_for(gate.wait(), timeout=2.0)
                    return json.dumps(
                        {"patch": {"description": "看图修正"}, "reason": "ok"},
                        ensure_ascii=False,
                    )
                finally:
                    active -= 1

        editor = StickerAIEditor(
            store,
            captioner=_ConcurrentCaptioner(),  # type: ignore[arg-type]
            storage_dir=storage_dir,
            max_concurrency=3,
        )
        res = await editor.preview_edits(ids=ids, instruction="看图", vision=True)
        assert peak == 3
        assert [it.id for it in res.items] == ids


# ---------------------------------------------------------------------------
# 3. Dynamic bot client reuse, hot-config safety, vision_available & trace/usage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_reuses_bot_llm_getter_and_respects_config_hot_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "config.json"
    base_cfg = AppConfig(
        llm=LLMConfig(
            api_key="old-key",
            base_url="https://fake.local/v1",
            model="model-v1",
            default_effort="medium",
        ),
        vision=VisionConfig(enabled=True, api_key="vis-key", model="vis-v1"),
    )
    cfg_path.write_text(base_cfg.model_dump_json(indent=2), encoding="utf-8")

    async with Database(tmp_path / "reuse.db") as db:
        u_store = UsageStore(db)
        await u_store.init()
        store = StickerStore(
            db, StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes(99), description="原描述", use_vlm=False
        )
        assert rec is not None

        bot_recorded: list[dict[str, Any]] = []
        bot_llm = LLMClient(
            base_cfg.llm,
            openai_client=_make_fake_openai(
                content_fn=lambda _kw: json.dumps(
                    {
                        "items": [
                            {
                                "id": rec.id,
                                "patch": {"description": "复用Bot连接池"},
                                "reason": "ok",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                recorded_kwargs=bot_recorded,
            ),
        )
        bot_cap = ImageCaptioner(db, base_cfg.vision)
        await bot_cap.init()

        temp_created: list[dict[str, Any]] = []
        temp_closed: list[bool] = []
        real_llm_cls = LLMClient

        def _patched_llm_client(cfg: LLMConfig, **kw: Any) -> LLMClient:
            temp_created.append({"model": cfg.model, "api_key": cfg.api_key})
            client_inst = real_llm_cls(
                cfg,
                openai_client=_make_fake_openai(
                    content_fn=lambda _k: json.dumps(
                        {
                            "items": [
                                {
                                    "id": rec.id,
                                    "patch": {"description": "热改后新客户端"},
                                    "reason": "ok",
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    recorded_kwargs=[],
                ),
                **kw,
            )
            orig_close = client_inst.close

            async def _tracked_close() -> None:
                temp_closed.append(True)
                await orig_close()

            client_inst.close = _tracked_close  # type: ignore[method-assign]
            return client_inst

        monkeypatch.setattr("spectra.webui.LLMClient", _patched_llm_client)

        try:
            app = create_webui_app(
                WebUIConfig(auth_token="tok-123"),
                config_path=cfg_path,
                sticker_store=store,
                usage_store=u_store,
                llm_client_getter=lambda: bot_llm,
                captioner_getter=lambda: bot_cap,
            )
            async with app.test_app() as ta:
                client = ta.test_client()
                headers = {"Authorization": "Bearer tok-123"}

                # 1) GET /api/stickers reports vision_available=True
                r_list = await client.get("/api/stickers", headers=headers)
                assert r_list.status_code == 200
                assert (await r_list.get_json())["vision_available"] is True

                # 2) Steady state: reuses bot_llm, no temp client created, effort="none"
                r1 = await client.post(
                    "/api/stickers/ai/preview",
                    headers=headers,
                    json={"ids": [rec.id], "instruction": "改名", "vision": False},
                )
                assert r1.status_code == 200
                data1 = await r1.get_json()
                assert data1["items"][0]["patch"] == {"description": "复用Bot连接池"}
                assert len(bot_recorded) == 1
                assert bot_recorded[0].get("reasoning_effort") == "none"
                assert temp_created == []

                # 3) User updates config.json (new llm.model + disables vision)
                updated_cfg = base_cfg.model_copy(
                    update={
                        "llm": base_cfg.llm.model_copy(update={"model": "model-v2"}),
                        "vision": base_cfg.vision.model_copy(update={"enabled": False}),
                    }
                )
                cfg_path.write_text(
                    updated_cfg.model_dump_json(indent=2), encoding="utf-8"
                )

                # GET /api/stickers immediately reflects vision_available=False
                r_list2 = await client.get("/api/stickers", headers=headers)
                assert r_list2.status_code == 200
                assert (await r_list2.get_json())["vision_available"] is False

                # Preview MUST NOT reuse stale bot_llm; creates temp client & closes it!
                r2 = await client.post(
                    "/api/stickers/ai/preview",
                    headers=headers,
                    json={"ids": [rec.id], "instruction": "改名2", "vision": False},
                )
                assert r2.status_code == 200
                data2 = await r2.get_json()
                assert data2["items"][0]["patch"] == {"description": "热改后新客户端"}
                assert len(bot_recorded) == 1  # stale bot_llm untouched!
                assert temp_created == [{"model": "model-v2", "api_key": "old-key"}]
                assert temp_closed == [True]

                # Vision preview after disabling vision MUST return 400 (not stale cap)
                r_vis = await client.post(
                    "/api/stickers/ai/preview",
                    headers=headers,
                    json={"ids": [rec.id], "instruction": "看图", "vision": True},
                )
                assert r_vis.status_code == 400

            # Verify UsageStore + ModelCallStore recorded both calls cleanly
            usage_snap = await u_store.query_summary(window="all")
            assert usage_snap["totals"]["request_count"] == 2
        finally:
            await bot_llm.close()
            await bot_cap.close()


def test_main_wires_llm_and_captioner_getters_to_webui_server() -> None:
    src = inspect.getsource(spectra_main._run_bot)
    assert "llm_client_getter=" in src
    assert "captioner_getter=" in src


@pytest.mark.asyncio
async def test_webui_missing_baseline_config_respects_newly_written_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-2 regression: when config.json didn't exist at startup (baseline=None),
    newly written config.json overrides stale client instead of reusing it.
    """
    cfg_path = tmp_path / "missing_at_start.json"
    assert not cfg_path.exists()

    async with Database(tmp_path / "no_base.db") as db:
        u_store = UsageStore(db)
        await u_store.init()
        store = StickerStore(
            db, StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes(311), description="初始", use_vlm=False
        )
        assert rec is not None

        stale_recorded: list[dict[str, Any]] = []
        stale_llm = LLMClient(
            LLMConfig(
                api_key="old-key",
                base_url="https://fake.local/v1",
                model="stale-model",
            ),
            openai_client=_make_fake_openai(
                content_fn=lambda _kw: json.dumps(
                    {"items": [{"id": rec.id, "patch": {}, "reason": ""}]}
                ),
                recorded_kwargs=stale_recorded,
            ),
        )
        stale_cap = ImageCaptioner(
            db, VisionConfig(enabled=True, api_key="old-vis", model="vis-old")
        )
        await stale_cap.init()

        temp_models: list[str] = []
        real_llm_cls = LLMClient

        def _patched_llm(cfg: LLMConfig, **kw: Any) -> LLMClient:
            temp_models.append(cfg.model)
            return real_llm_cls(
                cfg,
                openai_client=_make_fake_openai(
                    content_fn=lambda _k: json.dumps(
                        {
                            "items": [
                                {
                                    "id": rec.id,
                                    "patch": {"description": "新配置生效"},
                                    "reason": "ok",
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    recorded_kwargs=[],
                ),
                **kw,
            )

        monkeypatch.setattr("spectra.webui.LLMClient", _patched_llm)

        try:
            app = create_webui_app(
                WebUIConfig(auth_token="tok-p2"),
                config_path=cfg_path,
                sticker_store=store,
                usage_store=u_store,
                llm_client_getter=lambda: stale_llm,
                captioner_getter=lambda: stale_cap,
            )
            # Now write config.json AFTER app creation
            new_cfg = AppConfig(
                llm=LLMConfig(
                    api_key="new-key",
                    base_url="https://fake.local/v1",
                    model="fresh-model",
                ),
                vision=VisionConfig(enabled=False, api_key=""),
            )
            cfg_path.write_text(new_cfg.model_dump_json(indent=2), encoding="utf-8")

            async with app.test_app() as ta:
                client = ta.test_client()
                headers = {"Authorization": "Bearer tok-p2"}

                r_list = await client.get("/api/stickers", headers=headers)
                assert r_list.status_code == 200
                assert (await r_list.get_json())["vision_available"] is False

                r_prev = await client.post(
                    "/api/stickers/ai/preview",
                    headers=headers,
                    json={"ids": [rec.id], "instruction": "改名", "vision": False},
                )
                assert r_prev.status_code == 200
                assert (await r_prev.get_json())["items"][0]["patch"] == {
                    "description": "新配置生效"
                }
                assert stale_recorded == []
                assert temp_models == ["fresh-model"]
        finally:
            await stale_llm.close()
            await stale_cap.close()


# ---------------------------------------------------------------------------
# 4. Frontend ESM helper unit tests & static HTML/JS/CSS contracts
# ---------------------------------------------------------------------------


def _run_node_esm(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node is not installed in test environment")
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"node exited {proc.returncode}:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    return json.loads(proc.stdout.strip())


def test_frontend_pr123_esm_helpers_ime_summary_inline_edit_and_errors() -> None:
    js_path = (
        Path(__file__).resolve().parents[1] / "spectra" / "static" / "webui.js"
    ).as_uri()
    script = f"""
import {{
  STICKER_AI_PREVIEW_CONCURRENCY,
  isImeComposingKeyEvent,
  shouldSubmitOnEnterKey,
  buildStickerAiSummaryText,
  getEffectiveStickerAiPatch,
  resolveStickerAiCardDraftValues,
  buildEditedStickerAiPatch,
  formatStickerAiHttpError,
}} from {json.dumps(js_path)};

const before = {{
  description: "原描述",
  category: "daily",
  ocr_text: "原字",
  emotion_tags: ["无语", "翻白眼"],
  usage_scenarios: ["吐槽"],
}};

const editedOk = buildEditedStickerAiPatch(before, {{
  description: "  柴犬偷笑  ",
  category: "happy",
  ocr_text: "原字",
  emotion_tags: "偷笑、开心，偷笑",
  usage_scenarios: "吐槽",
}});

const editedBack = buildEditedStickerAiPatch(before, {{
  description: "原描述",
  category: "daily",
  ocr_text: "原字",
  emotion_tags: "无语、翻白眼",
  usage_scenarios: "吐槽",
}});

const editedInvalid = buildEditedStickerAiPatch(before, {{
  description: "x".repeat(81),
  category: "c".repeat(25),
  ocr_text: "o".repeat(121),
  emotion_tags: "a,b,c,d,e,f,g",
  usage_scenarios: "1,2,3,4,5,6",
}});

const editedMap = new Map([[42, editedOk.patch]]);
const rawInvalidDraft = {{
  description: "原描述",
  category: "daily",
  ocr_text: "原字",
  emotion_tags: "a、b、c、d、e、f、g",
  usage_scenarios: "吐槽",
}};
const draftMap = new Map([[42, rawInvalidDraft]]);
const restoredInvalidDraft = resolveStickerAiCardDraftValues(
  {{ id: 42, before, patch: {{ description: "AI版" }} }},
  new Map([[42, {{}}]]),
  draftMap
);
const restoredFallbackDraft = resolveStickerAiCardDraftValues(
  {{ id: 43, before, patch: {{ description: "AI版" }} }},
  new Map(),
  draftMap
);

const out = {{
  concurrency: STICKER_AI_PREVIEW_CONCURRENCY,
  restoredInvalidDraft,
  restoredFallbackDraft,
  imeComposing: isImeComposingKeyEvent({{ isComposing: true, key: "Enter" }}),
  ime229: isImeComposingKeyEvent({{ keyCode: 229, key: "Enter" }}),
  imeProcess: isImeComposingKeyEvent({{ key: "Process" }}),
  submitPlain: shouldSubmitOnEnterKey({{ key: "Enter", isComposing: false }}),
  submitImeBlocked: shouldSubmitOnEnterKey({{ key: "Enter", isComposing: true }}),
  submit229Blocked: shouldSubmitOnEnterKey({{ key: "Enter", keyCode: 229 }}),
  submitShiftBlocked: shouldSubmitOnEnterKey(
    {{ key: "Enter", shiftKey: true }},
    {{ multiline: true }}
  ),
  submitCtrlBlocked: shouldSubmitOnEnterKey({{ key: "Enter", ctrlKey: true }}),
  summaryNoErr: buildStickerAiSummaryText({{
    checkedCount: 46,
    changedCount: 5,
    unchangedCount: 41,
  }}),
  summaryWithErr: buildStickerAiSummaryText({{
    checkedCount: 45,
    changedCount: 4,
    unchangedCount: 41,
    errorCount: 1,
  }}),
  editedOk,
  editedBack,
  editedInvalidErrorsCount: editedInvalid.errors.length,
  effectiveEdited: getEffectiveStickerAiPatch(
    {{ id: 42, patch: {{ description: "AI版" }} }},
    editedMap
  ),
  effectiveFallback: getEffectiveStickerAiPatch(
    {{ id: 43, patch: {{ description: "AI版" }} }},
    editedMap
  ),
  err409: formatStickerAiHttpError(409, ""),
  err422: formatStickerAiHttpError(422, ""),
  err500: formatStickerAiHttpError(500, ""),
  errDetail: formatStickerAiHttpError(400, "自定义错误"),
}};
console.log(JSON.stringify(out));
"""
    res = _run_node_esm(script)
    assert res["concurrency"] >= 2
    assert res["imeComposing"] is True
    assert res["ime229"] is True
    assert res["imeProcess"] is True
    assert res["submitPlain"] is True
    assert res["submitImeBlocked"] is False
    assert res["submit229Blocked"] is False
    assert res["submitShiftBlocked"] is False
    assert res["submitCtrlBlocked"] is False
    assert res["summaryNoErr"] == "共检查 46 张 · 建议修改 5 张 · 无需修改 41 张"
    assert (
        res["summaryWithErr"]
        == "共检查 45 张 · 建议修改 4 张 · 无需修改 41 张 · 异常 1 张"
    )
    assert res["editedOk"]["errors"] == []
    assert res["editedOk"]["patch"] == {
        "description": "柴犬偷笑",
        "category": "happy",
        "emotion_tags": ["偷笑", "开心"],
    }
    assert res["editedBack"]["unchanged"] is True
    assert res["editedBack"]["patch"] == {}
    assert res["editedInvalidErrorsCount"] == 5
    assert res["effectiveEdited"] == res["editedOk"]["patch"]
    assert res["effectiveFallback"] == {"description": "AI版"}
    assert "409" in res["err409"]
    assert "422" in res["err422"]
    assert "500" in res["err500"]
    assert res["errDetail"] == "自定义错误"
    # P1-1 regression: raw invalid draft survives re-render instead of reverting
    assert res["restoredInvalidDraft"]["emotion_tags_text"] == "a、b、c、d、e、f、g"
    assert res["restoredFallbackDraft"]["description"] == "AI版"


def test_frontend_pr123_static_contracts_and_zero_innerhtml() -> None:
    root = Path(__file__).resolve().parents[1] / "spectra" / "static"
    html = (root / "webui.html").read_text(encoding="utf-8")
    js = (root / "webui.js").read_text(encoding="utf-8")
    css = (root / "webui.css").read_text(encoding="utf-8")

    # HTML elements
    assert 'id="sticker-modal-ai-input"' in html
    assert 'id="sticker-ai-summary"' in html
    assert 'id="sticker-ai-vision-hint"' in html
    assert "Enter" in html

    # JS contracts: keyboard IME guard, one-click apply, default vision, inline edit
    assert "handleApplySingleStickerAiPreview" in js
    assert 'applyBtn.id = "sticker-modal-ai-apply"' in js
    assert 'applyBtn.textContent = "一键应用并保存"' in js
    assert 'fillBtn.textContent = "填入表单微调"' in js
    assert "ui.singleVision.checked = visionReady" in js
    assert "stickerAiState.editedPatches" in js
    assert "stickerAiState.editedDrafts" in js
    assert "stickerAiState.editingIds" in js
    assert "stickerAiState.singleOpSeq" in js
    assert "isImeComposingKeyEvent(ev)" in js
    assert "ev.stopPropagation()" in js
    # P1-2: abort sibling workers on fatal error & sort/re-render multi-batch followup
    assert "abortSiblingWorkers(controller)" in js
    # P1-3: grid cache syncs even if single modal closes mid-apply
    apply_fn_start = js.index("async function handleApplySingleStickerAiPreview()")
    apply_fn_end = js.index("function _renderSingleStickerAiPreview(")
    apply_fn = js[apply_fn_start:apply_fn_end]
    assert apply_fn.index("_applyUpdatedStickersToGrid(") < apply_fn.index(
        "mySingleSeq !== stickerAiState.singleOpSeq"
    )
    assert "invalidateStickerLoads();" in apply_fn
    assert "closeStickerModal({ force: true })" in apply_fn
    # P2-1: any non-IME Enter in #sticker-modal-ai-input prevents form submit
    single_key_start = js.index("if (ui.singleInput) {")
    single_key_end = js.index("if (ui.instruction) {", single_key_start)
    single_key_block = js[single_key_start:single_key_end]
    assert single_key_block.index("ev.preventDefault()") < single_key_block.index(
        "shouldSubmitOnEnterKey("
    )

    # Ensure zero innerHTML in the entire Sticker AI section
    ai_start = js.index("/* ---------- Sticker AI Editor")
    ai_end = js.index("// === Reply Reference Library")
    assert "innerHTML" not in js[ai_start:ai_end]

    # CSS classes for compact single preview, summary bar, and inline editor
    assert ".sticker-ai-summary-bar" in css
    assert ".sticker-ai-inline-editor" in css
    assert ".sticker-ai-vision-hint" in css
