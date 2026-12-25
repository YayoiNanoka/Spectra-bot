"""Tests for PR #118: concurrent-safe sticker metadata patch, CAS re-embed,
stateless AI sticker editor, WebUI AI endpoints, and frontend ESM helpers.
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from spectra.config import (
    AppConfig,
    EmbeddingConfig,
    LLMConfig,
    StickerConfig,
    VisionConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.embedding import EmbeddingClient, EmbeddingResult
from spectra.llm import LLMClient, LLMResponse
from spectra.model_calls import (
    PROTECTED_BACKGROUND_SCENES,
    ModelCallStore,
    is_background_trace_id,
)
from spectra.model_transport import ModelCallEvent, TokenUsage
from spectra.sticker_ai_editor import (
    StickerAIEditor,
    StickerAIEditorError,
    StickerMetadataPatch,
)
from spectra.stickers import (
    StickerStore,
    compute_sticker_metadata_revision,
)
from spectra.usage import UsageStore, is_global_usage_scene, resolve_usage_agent
from spectra.vision import ImageCaptioner
from spectra.webui import create_webui_app


def _make_png_bytes(color: tuple[int, int, int] = (200, 120, 80)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=(0, 0, 0))
    px = img.load()
    assert px is not None
    seed = color[0] * 131 + color[1] * 17 + color[2] * 3
    for gy in range(8):
        for gx in range(8):
            bit = (seed >> ((gy * 8 + gx) % 16)) ^ (gx * 3 + gy * 5 + color[0])
            val = 240 if (bit & 1) else 15
            for dy in range(4):
                for dx in range(4):
                    px[gx * 4 + dx, gy * 4 + dy] = (val, val, val)
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeEmbeddingClient:
    """Deterministic fake EmbeddingClient with optional failure / delay hooks."""

    def __init__(
        self,
        *,
        model_tag: str = "fake-emb-v1",
        fail_texts: set[str] | None = None,
        delay_by_substring: dict[str, asyncio.Event] | None = None,
        started_by_substring: dict[str, asyncio.Event] | None = None,
    ) -> None:
        self._model_tag = model_tag
        self.fail_texts = fail_texts or set()
        self.delay_by_substring = delay_by_substring or {}
        self.started_by_substring = started_by_substring or {}
        self.calls: list[str] = []
        self.batch_calls: list[list[str]] = []

    def resolve_target_model_tag(self, *, asymmetric: bool = True) -> str:
        _ = asymmetric
        return self._model_tag

    @staticmethod
    def _vec_for(text: str) -> bytes:
        h = sum(ord(c) for c in text) % 100
        return struct.pack("<4f", 1.0, float(h) / 100.0, 0.5, 0.25)

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "",
        text_type: str = "document",
        dimensions: int | None = None,
    ) -> EmbeddingResult | None:
        _ = (scene, text_type, dimensions)
        self.calls.append(text)
        for sub, ev in self.started_by_substring.items():
            if sub in text:
                ev.set()
        for sub, gate in self.delay_by_substring.items():
            if sub in text:
                await gate.wait()
        if any(f in text for f in self.fail_texts):
            raise RuntimeError("embedding service unavailable")
        return EmbeddingResult(
            blob=self._vec_for(text),
            model_tag=self._model_tag,
            dimension=4,
        )

    async def embed_texts(
        self,
        texts: list[str],
        *,
        scene: str = "",
        text_type: str = "document",
        dimensions: int | None = None,
    ) -> list[EmbeddingResult | None]:
        _ = (scene, text_type, dimensions)
        self.batch_calls.append(list(texts))
        out: list[EmbeddingResult | None] = []
        for t in texts:
            if any(f in t for f in self.fail_texts):
                out.append(None)
            else:
                out.append(
                    EmbeddingResult(
                        blob=self._vec_for(t),
                        model_tag=self._model_tag,
                        dimension=4,
                    )
                )
        return out


class _FakeLLMClient:
    """Fake LLMClient returning scripted JSON responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._config = SimpleNamespace(api_key="test-key")

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        scene: str = "",
        role_label: str = "",
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "scene": scene,
                "role_label": role_label,
                "temperature": temperature,
                "kwargs": kwargs,
            }
        )
        content = self._responses.pop(0) if self._responses else '{"items": []}'
        return LLMResponse(content=content, model="fake-llm")


class _FakeCaptioner:
    """Fake ImageCaptioner for vision preview testing."""

    def __init__(
        self,
        responses: list[str | None],
        *,
        enabled: bool = True,
        api_key: str = "fake-vision-key",
    ) -> None:
        self._responses = list(responses)
        self._config = VisionConfig(enabled=enabled, api_key=api_key)
        self.calls: list[dict[str, Any]] = []

    async def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        *,
        prompt: str,
        include_montage_note: bool = True,
        scene: str = "vision_sticker",
    ) -> str | None:
        self.calls.append(
            {
                "size": len(raw_bytes),
                "prompt": prompt,
                "include_montage_note": include_montage_note,
                "scene": scene,
            }
        )
        return self._responses.pop(0) if self._responses else None


# ---------------------------------------------------------------------------
# 1. Revision determinism + concurrent-safe apply_metadata_patch & CAS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revision_ignores_usage_timestamps_and_enabled(tmp_path: Path) -> None:
    async with Database(tmp_path / "rev.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
        )
        await store.init()
        rec, status = await store.add_sticker_bytes(
            _make_png_bytes((10, 20, 30)),
            description="猫猫翻白眼",
            emotion_tags=["无语", "翻白眼"],
            usage_scenarios=["吐槽"],
            ocr_text="就这？",
            category="funny",
            use_vlm=False,
            now=1000,
        )
        assert status == "added" and rec is not None
        rev0 = compute_sticker_metadata_revision(rec)
        assert len(rev0) == 16

        # record_used increments use_count/last_used_at/updated_at -> revision unchanged
        await store.record_used([rec.id], now=2000)
        after_use = await store.get_sticker(rec.id)
        assert after_use is not None
        assert after_use.use_count == 1
        assert after_use.updated_at == 2000
        assert compute_sticker_metadata_revision(after_use) == rev0

        # Toggling enabled -> revision unchanged
        toggled = await store.update_sticker(rec.id, enabled=False)
        assert toggled is not None and toggled.enabled is False
        assert compute_sticker_metadata_revision(toggled) == rev0

        # Editing editable metadata -> revision changes
        edited, patch_status = await store.apply_metadata_patch(
            rec.id,
            patch={"description": "橘猫翻白眼"},
            expected_revision=rev0,
        )
        assert patch_status == "applied" and edited is not None
        assert compute_sticker_metadata_revision(edited) != rev0


@pytest.mark.asyncio
async def test_apply_metadata_patch_conflict_and_no_reembed_on_category_only(
    tmp_path: Path,
) -> None:
    emb = _FakeEmbeddingClient()
    async with Database(tmp_path / "patch.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb,
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes((11, 22, 33)),
            description="狗子捂脸笑",
            emotion_tags=["偷笑"],
            category="happy",
            use_vlm=False,
        )
        assert rec is not None and rec.embedding is not None
        orig_emb = rec.embedding
        rev0 = compute_sticker_metadata_revision(rec)
        emb.calls.clear()

        # Stale revision -> conflict, DB untouched
        cur, st = await store.apply_metadata_patch(
            rec.id,
            patch={"description": "不应写入"},
            expected_revision="0000000000000000",
        )
        assert st == "conflict" and cur is not None
        assert cur.description == "狗子捂脸笑"
        assert emb.calls == []

        # Category-only edit: retrieval_text unchanged -> keep existing embedding!
        updated, st2 = await store.apply_metadata_patch(
            rec.id,
            patch={"category": "meme"},
            expected_revision=rev0,
        )
        assert st2 == "applied" and updated is not None
        assert updated.category == "meme"
        assert updated.embedding == orig_emb
        assert emb.calls == []


@pytest.mark.asyncio
async def test_apply_metadata_patch_concurrent_enabled_and_cas_stale_embedding(
    tmp_path: Path,
) -> None:
    started_a = asyncio.Event()
    gate_a = asyncio.Event()
    emb = _FakeEmbeddingClient(
        delay_by_substring={"第一版描述": gate_a},
        started_by_substring={"第一版描述": started_a},
    )
    async with Database(tmp_path / "cas.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb,
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes((44, 55, 66)),
            description="初始描述",
            use_vlm=False,
        )
        assert rec is not None

        # Start slow edit A ("第一版描述")
        task_a = asyncio.create_task(
            store.apply_metadata_patch(rec.id, patch={"description": "第一版描述"})
        )
        await started_a.wait()

        # While A is awaiting embedding HTTP, concurrently toggle enabled=False
        # AND apply a newer edit B ("第二版最新描述")
        toggled = await store.update_sticker(rec.id, enabled=False)
        assert toggled is not None and toggled.enabled is False

        rec_b, st_b = await store.apply_metadata_patch(
            rec.id, patch={"description": "第二版最新描述"}
        )
        assert st_b == "applied" and rec_b is not None
        assert rec_b.enabled is False
        assert rec_b.embedding == _FakeEmbeddingClient._vec_for("第二版最新描述")

        # Now release slow embedding A -> CAS MUST NOT overwrite B's vector or enabled!
        gate_a.set()
        await task_a

        final = await store.get_sticker(rec.id)
        assert final is not None
        assert final.description == "第二版最新描述"
        assert final.enabled is False
        assert final.embedding == _FakeEmbeddingClient._vec_for("第二版最新描述")


@pytest.mark.asyncio
async def test_embedding_failure_leaves_pending_and_reembed_recovers(
    tmp_path: Path,
) -> None:
    emb = _FakeEmbeddingClient(fail_texts={"待补算描述"})
    async with Database(tmp_path / "pending.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb,
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes((77, 88, 99)),
            description="原始描述",
            use_vlm=False,
        )
        assert rec is not None and rec.embedding is not None

        updated, st = await store.apply_metadata_patch(
            rec.id,
            patch={"description": "待补算描述"},
        )
        assert st == "applied" and updated is not None
        assert updated.description == "待补算描述"
        assert updated.embedding is None
        assert updated.embedding_model == ""

        # Recover embedding service and run reembed_stale_stickers
        emb.fail_texts.clear()
        upd_cnt, fail_cnt = await store.reembed_stale_stickers()
        assert upd_cnt == 1 and fail_cnt == 0
        recovered = await store.get_sticker(rec.id)
        assert recovered is not None and recovered.embedding is not None
        assert recovered.embedding_model == "fake-emb-v1:sticker-v2"


# ---------------------------------------------------------------------------
# 2. StickerAIEditor: text, vision, followup, strict schema, unauthorized IDs
# ---------------------------------------------------------------------------


def test_metadata_patch_forbids_extra_and_enforces_limits() -> None:
    with pytest.raises(ValidationError):
        StickerMetadataPatch.model_validate({"enabled": False})
    with pytest.raises(ValidationError):
        StickerMetadataPatch.model_validate({"scope": "group:1"})
    with pytest.raises(ValidationError):
        StickerMetadataPatch.model_validate({"description": "x" * 81})
    with pytest.raises(ValidationError):
        StickerMetadataPatch.model_validate(
            {"emotion_tags": ["a", "b", "c", "d", "e", "f", "g"]}
        )

    ok = StickerMetadataPatch.model_validate(
        {
            "description": "  小猫震惊  ",
            "emotion_tags": ["震惊", "震惊", "  无语  ", ""],
            "usage_scenarios": ["吃瓜"],
        }
    )
    assert ok.to_patch_dict() == {
        "description": "小猫震惊",
        "emotion_tags": ["震惊", "无语"],
        "usage_scenarios": ["吃瓜"],
    }


@pytest.mark.asyncio
async def test_ai_editor_text_followup_rejects_bad_fields_and_unauth_ids(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "ai_text.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
        )
        await store.init()
        r1, _ = await store.add_sticker_bytes(
            _make_png_bytes((1, 2, 3)),
            description="狗子大笑",
            emotion_tags=["开心"],
            category="happy",
            use_vlm=False,
        )
        r2, _ = await store.add_sticker_bytes(
            _make_png_bytes((4, 5, 6)),
            description="猫猫睡觉",
            emotion_tags=["困"],
            category="sleep",
            use_vlm=False,
        )
        assert r1 is not None and r2 is not None

        llm = _FakeLLMClient(
            [
                json.dumps(
                    {
                        "items": [
                            {
                                "id": r1.id,
                                "patch": {
                                    "description": "柴犬大笑",
                                    "emotion_tags": ["开心"],  # unchanged -> stripped
                                },
                                "reason": "按要求把狗子改为柴犬",
                            },
                            {
                                "id": r2.id,
                                "patch": {"enabled": False},  # forbidden field!
                                "reason": "越权修改",
                            },
                            {
                                "id": 999999,  # unauthorized ID!
                                "patch": {"description": "越权ID"},
                                "reason": "越权",
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "items": [
                            {
                                "id": r1.id,
                                "patch": {"description": "柴犬开心大笑"},
                                "reason": "按追问补充情绪词",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        editor = StickerAIEditor(store, llm_client=llm)
        res = await editor.preview_edits(
            ids=[r1.id, r2.id],
            instruction="把狗子改成柴犬",
            vision=False,
        )
        assert res.vision_used is False
        assert llm.calls[0]["scene"] == "sticker_ai_edit"
        assert len(res.items) == 1
        assert res.items[0].id == r1.id
        assert res.items[0].patch == {"description": "柴犬大笑"}
        assert res.items[0].unchanged is False
        assert len(res.errors) == 2
        assert any(e.id == r2.id for e in res.errors)
        assert any(e.id == 999999 for e in res.errors)

        # Verify strictly read-only (DB unchanged)
        still_r1 = await store.get_sticker(r1.id)
        assert still_r1 is not None and still_r1.description == "狗子大笑"

        # Follow-up refinement passes previous_patches + followup_instruction
        res2 = await editor.preview_edits(
            ids=[r1.id],
            instruction="把狗子改成柴犬",
            vision=False,
            previous_patches={str(r1.id): {"description": "柴犬大笑"}},
            followup_instruction="再加个开心",
        )
        assert res2.items[0].patch == {"description": "柴犬开心大笑"}
        user_msg = llm.calls[1]["messages"][1]["content"]
        assert "previous_patch" in user_msg
        assert "再加个开心" in user_msg


@pytest.mark.asyncio
async def test_ai_editor_vision_mode_and_unavailable_error(tmp_path: Path) -> None:
    async with Database(tmp_path / "ai_vis.db") as db:
        storage_dir = tmp_path / "stickers"
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=storage_dir),
        )
        await store.init()
        r1, _ = await store.add_sticker_bytes(
            _make_png_bytes((20, 40, 60)),
            description="旧描述",
            use_vlm=False,
        )
        assert r1 is not None

        # Disabled / missing captioner -> explicit error, never silent fallback
        editor_no_vis = StickerAIEditor(
            store,
            captioner=_FakeCaptioner([], enabled=False),
            storage_dir=storage_dir,
        )
        with pytest.raises(StickerAIEditorError) as exc_info:
            await editor_no_vis.preview_edits(
                ids=[r1.id], instruction="看图重识", vision=True
            )
        assert exc_info.value.status_code == 400

        # Working captioner
        cap = _FakeCaptioner(
            [
                json.dumps(
                    {
                        "patch": {
                            "description": "蓝色方块表情",
                            "emotion_tags": ["冷静"],
                        },
                        "reason": "根据实际画面修正",
                    },
                    ensure_ascii=False,
                )
            ]
        )
        editor_vis = StickerAIEditor(store, captioner=cap, storage_dir=storage_dir)
        res = await editor_vis.preview_edits(
            ids=[r1.id], instruction="看图修正描述", vision=True
        )
        assert res.vision_used is True
        assert len(cap.calls) == 1
        assert cap.calls[0]["include_montage_note"] is True
        assert res.items[0].patch == {
            "description": "蓝色方块表情",
            "emotion_tags": ["冷静"],
        }


# ---------------------------------------------------------------------------
# 3. WebUI API: /api/stickers/ai/preview & /api/stickers/ai/apply
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_ai_endpoints_auth_csrf_replay_limits_and_roundtrip(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    emb = _FakeEmbeddingClient()
    async with Database(tmp_path / "webui_ai.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb,
        )
        await store.init()
        r1, _ = await store.add_sticker_bytes(
            _make_png_bytes((100, 110, 120)),
            description="原描述一",
            emotion_tags=["无语"],
            category="daily",
            use_vlm=False,
        )
        r2, _ = await store.add_sticker_bytes(
            _make_png_bytes((130, 140, 150)),
            description="原描述二",
            emotion_tags=["开心"],
            category="daily",
            use_vlm=False,
        )
        assert r1 is not None and r2 is not None

        llm = _FakeLLMClient(
            [
                json.dumps(
                    {
                        "items": [
                            {
                                "id": r1.id,
                                "patch": {"description": "AI纠错后描述一"},
                                "reason": "统一表述",
                            },
                            {
                                "id": r2.id,
                                "patch": {"description": "待补算失败向量"},
                                "reason": "测试向量降级",
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
        )

        app = create_webui_app(
            WebUIConfig(auth_token="secret-token-118"),
            config_path=cfg_path,
            sticker_store=store,
            llm_client=llm,
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            auth_headers = {"Authorization": "Bearer secret-token-118"}

            # 1) Auth check (401)
            r_unauth = await client.post(
                "/api/stickers/ai/preview",
                json={"ids": [r1.id], "instruction": "修改"},
            )
            assert r_unauth.status_code == 401

            # 2) CSRF cross-origin check (403)
            r_csrf = await client.post(
                "/api/stickers/ai/apply",
                headers={**auth_headers, "Origin": "https://evil.example"},
                json={"items": [{"id": r1.id, "revision": "abc", "patch": {}}]},
            )
            assert r_csrf.status_code == 403

            # 3) Replay read-only guard (403)
            r_replay = await client.post(
                "/api/stickers/ai/preview?run_id=eval_20260101_000000_abcd",
                headers=auth_headers,
                json={"ids": [r1.id], "instruction": "修改"},
            )
            assert r_replay.status_code == 403

            r_replay_apply = await client.post(
                "/api/stickers/ai/apply",
                headers=auth_headers,
                json={
                    "run_id": "eval_20260101_000000_abcd",
                    "items": [{"id": r1.id, "revision": "abc", "patch": {}}],
                },
            )
            assert r_replay_apply.status_code == 403

            # 4) Validation limits (422) including int64 overflow (P2-6)
            r_too_many_text = await client.post(
                "/api/stickers/ai/preview",
                headers=auth_headers,
                json={
                    "ids": list(range(1, 18)),
                    "instruction": "修改",
                    "vision": False,
                },
            )
            assert r_too_many_text.status_code == 422

            r_too_many_vis = await client.post(
                "/api/stickers/ai/preview",
                headers=auth_headers,
                json={"ids": [1, 2, 3, 4, 5], "instruction": "修改", "vision": True},
            )
            assert r_too_many_vis.status_code == 422

            r_overflow_id = await client.post(
                "/api/stickers/ai/preview",
                headers=auth_headers,
                json={"ids": [1 << 63], "instruction": "修改", "vision": False},
            )
            assert r_overflow_id.status_code == 422

            r_extra_field = await client.post(
                "/api/stickers/ai/apply",
                headers=auth_headers,
                json={
                    "items": [
                        {
                            "id": r1.id,
                            "revision": compute_sticker_metadata_revision(r1),
                            "patch": {"enabled": False},
                        }
                    ]
                },
            )
            assert r_extra_field.status_code == 422

            # 5) GET /api/stickers exposes revision
            r_list = await client.get("/api/stickers", headers=auth_headers)
            assert r_list.status_code == 200
            list_data = await r_list.get_json()
            assert all(
                "revision" in s and len(s["revision"]) == 16
                for s in list_data["stickers"]
            )

            # 6) Full preview -> apply roundtrip (conflict + pending + not_found)
            r_prev = await client.post(
                "/api/stickers/ai/preview",
                headers=auth_headers,
                json={
                    "ids": [r1.id, r2.id],
                    "instruction": "润色描述",
                    "vision": False,
                },
            )
            assert r_prev.status_code == 200
            prev_data = await r_prev.get_json()
            assert len(prev_data["items"]) == 2
            llm_calls_after_preview = len(llm.calls)

            # Make r2's embedding fail to verify embedding_pending reporting
            emb.fail_texts.add("待补算失败向量")

            r_apply = await client.post(
                "/api/stickers/ai/apply",
                headers=auth_headers,
                json={
                    "items": [
                        {
                            "id": r1.id,
                            "revision": prev_data["items"][0]["revision"],
                            "patch": prev_data["items"][0]["patch"],
                        },
                        {
                            "id": r2.id,
                            "revision": prev_data["items"][1]["revision"],
                            "patch": prev_data["items"][1]["patch"],
                        },
                        {
                            "id": 99999,
                            "revision": "deadbeef12345678",
                            "patch": {"description": "不存在"},
                        },
                    ]
                },
            )
            assert r_apply.status_code == 200
            apply_data = await r_apply.get_json()
            # Apply must never call LLM
            assert len(llm.calls) == llm_calls_after_preview
            assert apply_data["applied"] == [r1.id, r2.id]
            assert apply_data["embedding_pending"] == [r2.id]
            assert apply_data["conflicts"] == []
            assert len(apply_data["failed"]) == 1
            assert apply_data["failed"][0]["id"] == 99999
            assert len(apply_data["stickers"]) == 2

            # Re-applying with stale revision reports conflict
            r_conflict = await client.post(
                "/api/stickers/ai/apply",
                headers=auth_headers,
                json={
                    "items": [
                        {
                            "id": r1.id,
                            "revision": prev_data["items"][0]["revision"],
                            "patch": {"description": "再次覆盖"},
                        }
                    ]
                },
            )
            assert r_conflict.status_code == 200
            conflict_data = await r_conflict.get_json()
            assert conflict_data["conflicts"] == [r1.id]
            assert conflict_data["applied"] == []

            # 7) P1-1: Single PUT with expected_revision returns 409 on conflict
            # and partial PUT preserves untouched enabled/category
            r_put_conflict = await client.put(
                f"/api/stickers/{r1.id}",
                headers=auth_headers,
                json={
                    "description": "过期编辑",
                    "expected_revision": prev_data["items"][0]["revision"],
                },
            )
            assert r_put_conflict.status_code == 409

            cur_r1 = await store.get_sticker(r1.id)
            assert cur_r1 is not None
            await store.update_sticker(r1.id, enabled=False)
            r_put_partial = await client.put(
                f"/api/stickers/{r1.id}",
                headers=auth_headers,
                json={
                    "description": "部分更新描述",
                    "expected_revision": compute_sticker_metadata_revision(cur_r1),
                },
            )
            assert r_put_partial.status_code == 200
            put_data = await r_put_partial.get_json()
            assert put_data["sticker"]["description"] == "部分更新描述"
            assert put_data["sticker"]["enabled"] is False
            assert put_data["sticker"]["category"] == "daily"


# ---------------------------------------------------------------------------
# 4. Frontend static checks & Node ESM runtime tests
# ---------------------------------------------------------------------------


def test_pr118_webui_static_and_node_esm() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    webui_js = repo_root / "spectra" / "static" / "webui.js"
    webui_html = repo_root / "spectra" / "static" / "webui.html"

    js_src = webui_js.read_text(encoding="utf-8")
    html_src = webui_html.read_text(encoding="utf-8")

    # Zero innerHTML in PR #118 section
    marker = "/* ---------- Sticker AI Editor (PR #118) ---------- */"
    ai_section_idx = js_src.index(marker)
    assert "innerHTML" not in js_src[ai_section_idx:]

    # Structural HTML assertions
    for dom_id in (
        'id="sticker-ai-modal"',
        'id="btn-sticker-select-all-filtered"',
        'id="btn-sticker-batch-ai"',
        'id="btn-sticker-ai-all"',
        'id="sticker-modal-ai-bar"',
        'id="sticker-modal-ai-input"',
        'id="sticker-modal-ai-vision"',
        'id="sticker-modal-ai-btn"',
    ):
        assert dom_id in html_src, f"Missing {dom_id} in webui.html"

    # Structural assertions for P1-1, P1-3, P2-3, P2-4
    assert "__stickerFilterKey" in js_src
    assert "state.stickerListLoading = false;" in js_src
    assert "cb.disabled = busy;" in js_src
    assert "stickerAiState.targetIds = stickerAiState.targetIds.filter(" in js_src

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for WebUI ESM tests"

    chk = subprocess.run(
        [node_bin, "--check", str(webui_js)],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert chk.returncode == 0, f"node --check failed: {chk.stderr}"

    esm_script = f"""
import assert from "node:assert/strict";
import {{
  STICKER_AI_TEXT_BATCH_SIZE,
  STICKER_AI_VISION_BATCH_SIZE,
  chunkStickerAiIds,
  selectAllFilteredStickerIds,
  buildStickerAiDiffEntries,
  applyStickerAiUpdatesInPlace,
  buildSingleStickerUpdatePayload,
  isStickerListSyncedWithFilter,
  mergeStickerAiFollowupBatch,
  isBackgroundCall,
}} from {json.dumps(webui_js.as_uri())};

assert.equal(STICKER_AI_TEXT_BATCH_SIZE, 16);
assert.equal(STICKER_AI_VISION_BATCH_SIZE, 4);

// 1) Select all filtered stickers (not truncated to first page of 36)
const filtered60 = Array.from({{ length: 60 }}, (_, i) => ({{
  id: i + 1,
  description: `desc-${{i + 1}}`,
  category: "catA",
  enabled: true,
}}));
const allFilteredIds = selectAllFilteredStickerIds(filtered60);
assert.equal(allFilteredIds.length, 60);
assert.equal(allFilteredIds[0], 1);
assert.equal(allFilteredIds[59], 60);

// 2) Chunking for text (<= 16) and vision (<= 4) with dedup
const ids35 = Array.from({{ length: 35 }}, (_, i) => i + 1);
const textChunks = chunkStickerAiIds([...ids35, 1, -2, 0], false);
assert.deepEqual(textChunks.map((c) => c.length), [16, 16, 3]);
const ids10 = Array.from({{ length: 10 }}, (_, i) => i + 1);
const visionChunks = chunkStickerAiIds(ids10, true);
assert.deepEqual(visionChunks.map((c) => c.length), [4, 4, 2]);

// 3) Field-level diff entries
const diffs = buildStickerAiDiffEntries(
  {{ description: "旧描述", emotion_tags: ["无语"], category: "catA" }},
  {{ description: "新描述", emotion_tags: ["无语", "吐槽"] }}
);
assert.equal(diffs.length, 2);
assert.equal(diffs[0].field, "description");
assert.equal(diffs[0].beforeText, "旧描述");
assert.equal(diffs[0].afterText, "新描述");
assert.equal(diffs[1].field, "emotion_tags");
assert.equal(diffs[1].afterText, "无语、吐槽");

// 4) In-place update respecting active filter
const current = [
  {{ id: 1, description: "a", category: "catA", enabled: true }},
  {{ id: 2, description: "b", category: "catA", enabled: true }},
  {{ id: 3, description: "c", category: "catA", enabled: true }},
];
const applied = applyStickerAiUpdatesInPlace(
  current,
  [
    {{ id: 1, description: "a-new", category: "catA", enabled: true }},
    {{ id: 2, description: "b-moved", category: "catB", enabled: true }},
  ],
  {{ category: "catA", q: "", includeDisabled: true }}
);
assert.deepEqual(applied.updatedIds, [1]);
assert.deepEqual(applied.removedIds, [2]);
assert.deepEqual(applied.stickers.map((s) => s.id), [1, 3]);
assert.equal(applied.stickers[0].description, "a-new");

// 5) P1-1 single-modal diff payload omits untouched enabled/category and sends revision
const singleDiff = buildSingleStickerUpdatePayload(
  {{
    description: "旧描述",
    category: "catA",
    ocr_text: "",
    emotion_tags: ["无语"],
    usage_scenarios: ["吐槽"],
    enabled: true,
    revision: "rev1234567890abc",
  }},
  {{
    description: "新描述",
    category: "catA",
    ocr_text: "",
    emotion_tags: ["无语"],
    usage_scenarios: ["吐槽"],
    enabled: true,
  }}
);
assert.equal(singleDiff.hasChanges, true);
assert.deepEqual(singleDiff.payload, {{
  description: "新描述",
  expected_revision: "rev1234567890abc",
}});

// 6) P1-2 filter sync guard rejects stale/loading lists
assert.equal(
  isStickerListSyncedWithFilter(true, '["a",""]', '["a",""]', false),
  true
);
assert.equal(
  isStickerListSyncedWithFilter(true, '["a",""]', '["b",""]', false),
  false
);
assert.equal(
  isStickerListSyncedWithFilter(true, '["a",""]', '["a",""]', true),
  false
);

// 7) P2-7 frontend background trace classification sync & safe integer check
assert.equal(isBackgroundCall({{ trace_id: "sticker_ai:abc123" }}), true);
assert.equal(isBackgroundCall({{ trace_id: "sticker_collect:100:abc123" }}), true);
assert.equal(isBackgroundCall({{ trace_id: "chat:100:abc123" }}), false);
assert.deepEqual(
  chunkStickerAiIds([Number.MAX_SAFE_INTEGER + 1, 1, 2], false),
  [[1, 2]]
);

// 8) P2-6 single-modal unchanged array text does NOT split tags containing "、"
const noSplit = buildSingleStickerUpdatePayload(
  {{
    description: "旧描述",
    category: "catA",
    ocr_text: "",
    emotion_tags: ["开心、激动"],
    usage_scenarios: ["打招呼"],
    origTagsText: "开心、激动",
    origScenariosText: "打招呼",
    enabled: true,
    revision: "rev1234567890abc",
  }},
  {{
    description: "新描述",
    category: "catA",
    ocr_text: "",
    emotion_tags: ["开心", "激动"],
    emotion_tags_text: "开心、激动",
    usage_scenarios: ["打招呼"],
    usage_scenarios_text: "打招呼",
    enabled: true,
  }}
);
assert.equal(noSplit.hasChanges, true);
assert.deepEqual(noSplit.payload, {{
  description: "新描述",
  expected_revision: "rev1234567890abc",
}});

// 9) P1-3 + P2-1 + P2-2 follow-up merge preserves user's unchecked state
const mergedFollowup = mergeStickerAiFollowupBatch(
  [
    {{ id: 1, patch: {{ description: "v1" }}, unchanged: false }},
    {{ id: 2, patch: {{ description: "v2" }}, unchanged: false }},
  ],
  new Set([2]),
  [
    {{ id: 1, patch: {{ description: "v1-refined" }}, unchanged: false }},
    {{ id: 3, patch: {{ description: "v3-new" }}, unchanged: false }},
  ]
);
assert.equal(mergedFollowup.items.length, 3);
assert.equal(mergedFollowup.items[0].patch.description, "v1-refined");
assert.equal(mergedFollowup.items[1].patch.description, "v2");
// User unchecked #1 earlier -> must stay unchecked; #2 stays checked; new #3 checked
assert.equal(mergedFollowup.selectedIds.has(1), false);
assert.equal(mergedFollowup.selectedIds.has(2), true);
assert.equal(mergedFollowup.selectedIds.has(3), true);

// 10) P2-2 AI-filled array with identical joined text still emits structured change
const aiSameTextDiffArray = buildSingleStickerUpdatePayload(
  {{
    description: "旧描述",
    category: "catA",
    ocr_text: "",
    emotion_tags: ["开心、激动"],
    usage_scenarios: ["打招呼"],
    origTagsText: "开心、激动",
    origScenariosText: "打招呼",
    aiFilledTags: ["开心", "激动"],
    aiFilledTagsText: "开心、激动",
    enabled: true,
    revision: "rev1234567890abc",
  }},
  {{
    description: "旧描述",
    category: "catA",
    ocr_text: "",
    emotion_tags: ["开心", "激动"],
    emotion_tags_text: "开心、激动",
    usage_scenarios: ["打招呼"],
    usage_scenarios_text: "打招呼",
    enabled: true,
  }}
);
assert.equal(aiSameTextDiffArray.hasChanges, true);
assert.deepEqual(aiSameTextDiffArray.payload, {{
  emotion_tags: ["开心", "激动"],
  expected_revision: "rev1234567890abc",
}});

console.log("PR118_ESM_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"Node ESM failed: {proc.stderr}\n{proc.stdout}"
    assert "PR118_ESM_OK" in proc.stdout


@pytest.mark.asyncio
async def test_webui_ai_preview_records_model_calls_and_usage_trace(
    tmp_path: Path,
) -> None:
    """Real client + mock HTTP test verifying ModelCallStore and UsageStore deltas."""
    assert is_background_trace_id("sticker_ai:abcdef123456") is True
    assert "sticker_ai_edit" in PROTECTED_BACKGROUND_SCENES
    assert "sticker_ai_edit_vision" in PROTECTED_BACKGROUND_SCENES
    assert resolve_usage_agent("sticker_ai_edit") == "speaker"
    assert is_global_usage_scene("sticker_ai_edit") is True
    assert resolve_usage_agent("sticker_ai_edit_vision") == "vision"
    assert is_global_usage_scene("sticker_ai_edit_vision") is True

    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    def _make_fake_openai(content: str, model: str) -> Any:
        parsed_obj = SimpleNamespace(
            model=model,
            usage=SimpleNamespace(
                prompt_tokens=80,
                completion_tokens=20,
                total_tokens=100,
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content,
                        tool_calls=None,
                        reasoning_content=None,
                    ),
                    finish_reason="stop",
                )
            ],
            model_dump=lambda mode="json": {
                "model": model,
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            },
        )
        raw_resp = SimpleNamespace(status_code=200, parse=lambda: parsed_obj)

        async def _create(**_kwargs: Any) -> Any:
            return parsed_obj

        async def _create_raw(**_kwargs: Any) -> Any:
            return raw_resp

        completions = SimpleNamespace(
            create=_create,
            with_raw_response=SimpleNamespace(create=_create_raw),
        )
        return SimpleNamespace(
            chat=SimpleNamespace(completions=completions),
            base_url="https://fake.local/v1/",
            close=lambda: asyncio.sleep(0),
        )

    def _emb_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={
                "model": "fake-emb",
                "data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}],
                "usage": {"prompt_tokens": 12, "total_tokens": 12},
            },
        )

    mc_store = ModelCallStore(tmp_path / "mc.db")
    emb_http = httpx.AsyncClient(transport=httpx.MockTransport(_emb_handler))
    try:
        async with Database(tmp_path / "trace_ai.db") as db:
            u_store = UsageStore(db)
            await u_store.init()
            # Intentionally construct real clients WITHOUT pre-attached usage_callback
            # to verify WebUI attaches u_store.record (P2-5).
            vis_content = json.dumps(
                {"patch": {"description": "看图新描述"}, "reason": "看图修正"},
                ensure_ascii=False,
            )
            real_captioner = ImageCaptioner(
                db,
                VisionConfig(enabled=True, api_key="vis-key", model="fake-vis"),
                openai_client=_make_fake_openai(vis_content, "fake-vis"),
            )
            await real_captioner.init()
            real_emb = EmbeddingClient(
                EmbeddingConfig(
                    api_key="emb-key",
                    base_url="https://fake.local/v1",
                    model="fake-emb",
                    dimensions=4,
                ),
                http_client=emb_http,
            )
            store = StickerStore(
                db,
                StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
                captioner=real_captioner,
                embedding_client=real_emb,
            )
            await store.init()
            r1, _ = await store.add_sticker_bytes(
                _make_png_bytes((5, 15, 25)),
                description="原描述",
                use_vlm=False,
            )
            assert r1 is not None

            text_content = json.dumps(
                {
                    "items": [
                        {
                            "id": r1.id,
                            "patch": {"description": "文本新描述"},
                            "reason": "文本修正",
                        }
                    ]
                },
                ensure_ascii=False,
            )
            real_llm = LLMClient(
                LLMConfig(
                    api_key="llm-key",
                    base_url="https://fake.local/v1",
                    model="fake-llm",
                ),
                openai_client=_make_fake_openai(text_content, "fake-llm"),
            )
            app = create_webui_app(
                WebUIConfig(auth_token="trace-token"),
                config_path=cfg_path,
                sticker_store=store,
                model_call_store=mc_store,
                usage_store=u_store,
                llm_client=real_llm,
            )
            async with app.test_app() as test_app:
                client = test_app.test_client()
                headers = {"Authorization": "Bearer trace-token"}

                # 1) Text preview -> records sticker_ai_edit in both stores
                r_txt = await client.post(
                    "/api/stickers/ai/preview",
                    headers=headers,
                    json={"ids": [r1.id], "instruction": "修改描述", "vision": False},
                )
                assert r_txt.status_code == 200
                txt_data = await r_txt.get_json()

                # 2) Vision preview -> records sticker_ai_edit_vision in both stores
                r_vis = await client.post(
                    "/api/stickers/ai/preview",
                    headers=headers,
                    json={"ids": [r1.id], "instruction": "看图修改", "vision": True},
                )
                assert r_vis.status_code == 200

                # 3) Apply -> triggers embedding_sticker in UsageStore & ModelCallStore
                r_app = await client.post(
                    "/api/stickers/ai/apply",
                    headers=headers,
                    json={
                        "items": [
                            {
                                "id": r1.id,
                                "revision": txt_data["items"][0]["revision"],
                                "patch": txt_data["items"][0]["patch"],
                            }
                        ]
                    },
                )
                assert r_app.status_code == 200

            mc_store.flush()
            # Insert a non-matching trace with 'X' instead of '_' to verify LIKE escape
            mc_store.record(
                ModelCallEvent(
                    scene="chat_reply",
                    role_label="chat_reply",
                    protocol="openai_chat",
                    provider_host="fake.local",
                    endpoint_path="/v1/chat/completions",
                    model="fake-llm",
                    status="ok",
                    http_status=200,
                    started_at=1700000001.0,
                    latency_ms=5.0,
                    usage=TokenUsage(input_tokens=1, output_tokens=1),
                    request_payload={},
                    response_payload={},
                    reasoning_content="",
                    output_text="",
                    error_code="",
                    error_body="",
                    trace_id="stickerXai:fake1234",
                    session_key="group:1",
                )
            )
            mc_store.flush()
            rows = mc_store.list_calls(background_only=True, limit=20)
            mc_scenes = {row["scene"] for row in rows}
            assert "sticker_ai_edit" in mc_scenes
            assert "sticker_ai_edit_vision" in mc_scenes
            assert "embedding_sticker" in mc_scenes
            assert all(row["trace_id"] != "stickerXai:fake1234" for row in rows)
            assert all(str(row["trace_id"]).startswith("sticker_ai:") for row in rows)

            # Real UsageStore deltas (NO manual u_store.record!)
            snap = await u_store.query_summary(window="all")
            by_scene = {row["scene"]: row["request_count"] for row in snap["by_scene"]}
            assert by_scene.get("sticker_ai_edit", 0) == 1
            assert by_scene.get("sticker_ai_edit_vision", 0) == 1
            assert by_scene.get("embedding_sticker", 0) == 1

            await real_llm.close()
            await real_captioner.close()
            await real_emb.close()
    finally:
        await emb_http.aclose()
        mc_store.close()


@pytest.mark.asyncio
async def test_p1_2_reembed_dirty_second_pass_never_overwrites_v2_model(
    tmp_path: Path,
) -> None:
    """Dual-store, dual-model, 2-pass _reembed_dirty regression test."""
    pass0_started = asyncio.Event()
    pass0_gate = asyncio.Event()

    class _GatedBatchEmbedder(_FakeEmbeddingClient):
        async def embed_texts(
            self,
            texts: list[str],
            *,
            scene: str = "",
            text_type: str = "document",
            dimensions: int | None = None,
        ) -> list[EmbeddingResult | None]:
            if any("第一张" in t for t in texts):
                pass0_started.set()
                await pass0_gate.wait()
            return await super().embed_texts(
                texts, scene=scene, text_type=text_type, dimensions=dimensions
            )

    emb_v1 = _GatedBatchEmbedder(model_tag="model-v1")
    emb_v2 = _FakeEmbeddingClient(model_tag="model-v2")
    async with Database(tmp_path / "dual_pass.db") as db:
        cfg = StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        store_v1 = StickerStore(db, cfg, embedding_client=emb_v1)
        store_v2 = StickerStore(db, cfg, embedding_client=emb_v2)
        await store_v1.init()

        r1, _ = await store_v1.add_sticker_bytes(
            _make_png_bytes((10, 50, 90)), description="第一张旧向量", use_vlm=False
        )
        r2, _ = await store_v1.add_sticker_bytes(
            _make_png_bytes((200, 10, 40)), description="第二张待补算", use_vlm=False
        )
        assert r1 is not None and r2 is not None
        # Downgrade r1 to legacy model so store_v1 pass 0 picks it up
        await db.execute(
            "UPDATE stickers SET embedding_model = 'legacy-v0' WHERE id = ?",
            (r1.id,),
        )

        # Start store_v1 background reembed task
        task_v1 = store_v1.start_reembed_task(batch_size=10, max_concurrency=1)
        assert task_v1 is not None
        await pass0_started.wait()

        # Concurrently: store_v2 updates r1 with model-v2:sticker-v2,
        # AND r2 has its embedding invalidated (flagging store_v1._reembed_dirty=True)
        v2_blob = _FakeEmbeddingClient._vec_for("r1-v2-vector")
        await db.execute(
            "UPDATE stickers SET embedding = ?, embedding_model = ? WHERE id = ?",
            (v2_blob, "model-v2:sticker-v2", r1.id),
        )
        await db.execute(
            "UPDATE stickers SET embedding = NULL, embedding_model = '' WHERE id = ?",
            (r2.id,),
        )
        store_v1._reembed_dirty = True

        pass0_gate.set()
        await task_v1

        final_r1 = await store_v2.get_sticker(r1.id)
        final_r2 = await store_v2.get_sticker(r2.id)
        assert final_r1 is not None and final_r2 is not None
        # r1 MUST keep model-v2:sticker-v2 (never overwritten back to model-v1!)
        assert final_r1.embedding == v2_blob
        assert final_r1.embedding_model == "model-v2:sticker-v2"
        # r2 (missing vector) WAS compensated in pass 1
        assert final_r2.embedding is not None
        assert final_r2.embedding_model == "model-v1:sticker-v2"


@pytest.mark.asyncio
async def test_p2_1_phase2_commit_failure_does_not_claim_has_embedding(
    tmp_path: Path,
) -> None:
    emb = _FakeEmbeddingClient(model_tag="model-v1")
    async with Database(tmp_path / "commit_fail.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb,
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes((33, 66, 99)), description="初始", use_vlm=False
        )
        assert rec is not None

        orig_tx = db.transaction
        tx_calls = 0

        class _FailingSecondTx:
            def __init__(self) -> None:
                self._cm = orig_tx()

            async def __aenter__(self) -> Any:
                return await self._cm.__aenter__()

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                await self._cm.__aexit__(
                    RuntimeError, RuntimeError("commit fail"), None
                )
                raise RuntimeError("simulated COMMIT failure")

        def _patched_tx() -> Any:
            nonlocal tx_calls
            tx_calls += 1
            if tx_calls == 2:
                return _FailingSecondTx()
            return orig_tx()

        db.transaction = _patched_tx  # type: ignore[method-assign]
        try:
            updated, st = await store.apply_metadata_patch(
                rec.id, patch={"description": "已提交元数据"}
            )
        finally:
            db.transaction = orig_tx  # type: ignore[method-assign]

        assert st == "applied"
        assert updated is not None
        assert updated.description == "已提交元数据"
        # Because phase-2 COMMIT failed & rolled back, embedding MUST be None
        # and the pending lease must be released back to ""!
        assert updated.embedding is None
        assert updated.embedding_model == ""


@pytest.mark.asyncio
async def test_p1_1_reverse_order_v1_pass1_never_hijacks_inflight_v2(
    tmp_path: Path,
) -> None:
    """Real 2-pass dirty trigger + dimensions_mode='never' (target_model=None)."""
    v1_pass0_started = asyncio.Event()
    v1_pass0_gate = asyncio.Event()
    v2_started = asyncio.Event()
    v2_gate = asyncio.Event()

    class _GatedV1Embedder(_FakeEmbeddingClient):
        async def embed_texts(
            self,
            texts: list[str],
            *,
            scene: str = "",
            text_type: str = "document",
            dimensions: int | None = None,
        ) -> list[EmbeddingResult | None]:
            if any("旧向量图" in t for t in texts):
                v1_pass0_started.set()
                await v1_pass0_gate.wait()
            return await super().embed_texts(
                texts, scene=scene, text_type=text_type, dimensions=dimensions
            )

    class _NeverDimV2Embedder(_FakeEmbeddingClient):
        def resolve_target_model_tag(self, *, asymmetric: bool = True) -> str | None:  # type: ignore[override]
            _ = asymmetric
            return None

    emb_v1 = _GatedV1Embedder(model_tag="model-v1")
    emb_v2 = _NeverDimV2Embedder(
        model_tag="model-v2-auto",
        delay_by_substring={"V2在途新描述": v2_gate},
        started_by_substring={"V2在途新描述": v2_started},
    )
    async with Database(tmp_path / "reverse_order_lease.db") as db:
        cfg = StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        store_v1 = StickerStore(db, cfg, embedding_client=emb_v1)
        store_v2 = StickerStore(db, cfg, embedding_client=emb_v2)
        await store_v1.init()

        r0, _ = await store_v1.add_sticker_bytes(
            _make_png_bytes((5, 55, 105)), description="旧向量图", use_vlm=False
        )
        r1, _ = await store_v2.add_sticker_bytes(
            _make_png_bytes((15, 75, 135)), description="初始描述", use_vlm=False
        )
        r2, _ = await store_v1.add_sticker_bytes(
            _make_png_bytes((225, 25, 65)), description="待触发二轮", use_vlm=False
        )
        assert r0 is not None and r1 is not None and r2 is not None
        await db.execute(
            "UPDATE stickers SET embedding_model = 'legacy-v0' WHERE id = ?",
            (r0.id,),
        )

        # Start store_v1 background reembed task (Pass 0 blocks on r0)
        task_v1 = store_v1.start_reembed_task(batch_size=10, max_concurrency=1)
        assert task_v1 is not None
        await v1_pass0_started.wait()

        # While v1 Pass 0 is blocked:
        # 1) v2 (with resolve_target_model_tag() == None) claims r1 with active lease
        task_v2 = asyncio.create_task(
            store_v2.apply_metadata_patch(r1.id, patch={"description": "V2在途新描述"})
        )
        await v2_started.wait()

        # 2) Concurrently invalidate r2 via store_v1 (sets _reembed_dirty=True)
        emb_v1.fail_texts.add("二轮补算描述")
        await store_v1.apply_metadata_patch(
            r2.id, patch={"description": "二轮补算描述"}
        )
        emb_v1.fail_texts.clear()

        # Release v1 Pass 0 -> v1 enters Pass 1 (compensation pass) while v2 is STILL
        # in flight! Pass 1 MUST fill r2 and MUST NOT hijack r1's active lease!
        v1_pass0_gate.set()
        upd_v1, fail_v1 = await task_v1
        assert fail_v1 == 0
        assert upd_v1 == 2  # r0 in Pass 0 + r2 in Pass 1
        assert len(emb_v1.batch_calls) == 2

        # Release v2 Phase 2 -> r1 gets v2 vector cleanly!
        v2_gate.set()
        final_r1, st = await task_v2
        assert st == "applied" and final_r1 is not None
        assert final_r1.embedding == _FakeEmbeddingClient._vec_for("V2在途新描述")
        assert final_r1.embedding_model == "model-v2-auto:sticker-v2"


@pytest.mark.asyncio
async def test_p2_1_category_put_does_not_hijack_other_models_active_lease(
    tmp_path: Path,
) -> None:
    v2_started = asyncio.Event()
    v2_gate = asyncio.Event()
    emb_v1 = _FakeEmbeddingClient(model_tag="model-v1")
    emb_v2 = _FakeEmbeddingClient(
        model_tag="model-v2",
        delay_by_substring={"V2租约保护": v2_gate},
        started_by_substring={"V2租约保护": v2_started},
    )
    async with Database(tmp_path / "p2_1_lease.db") as db:
        cfg = StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        store_v1 = StickerStore(db, cfg, embedding_client=emb_v1)
        store_v2 = StickerStore(db, cfg, embedding_client=emb_v2)
        await store_v1.init()

        r1, _ = await store_v2.add_sticker_bytes(
            _make_png_bytes((40, 120, 200)),
            description="旧文",
            category="old",
            use_vlm=False,
        )
        assert r1 is not None

        task_v2 = asyncio.create_task(
            store_v2.apply_metadata_patch(r1.id, patch={"description": "V2租约保护"})
        )
        await v2_started.wait()
        emb_v1.calls.clear()

        # store_v1 edits ONLY category via update_sticker (reembed_if_missing=True):
        # MUST NOT touch lease or call emb_v1!
        cat_res = await store_v1.update_sticker(r1.id, category="new_cat")
        assert cat_res is not None and cat_res.category == "new_cat"
        assert emb_v1.calls == []

        v2_gate.set()
        final_r1, _ = await task_v2
        assert final_r1 is not None
        assert final_r1.category == "new_cat"
        assert final_r1.embedding_model == "model-v2:sticker-v2"


@pytest.mark.asyncio
async def test_p2_2_background_cas_bidirectional_nullness_prevents_aba(
    tmp_path: Path,
) -> None:
    started = asyncio.Event()
    gate = asyncio.Event()

    class _GatedEmbed(_FakeEmbeddingClient):
        async def embed_texts(
            self,
            texts: list[str],
            *,
            scene: str = "",
            text_type: str = "document",
            dimensions: int | None = None,
        ) -> list[EmbeddingResult | None]:
            started.set()
            await gate.wait()
            return await super().embed_texts(
                texts, scene=scene, text_type=text_type, dimensions=dimensions
            )

    emb = _GatedEmbed(model_tag="model-v1")
    async with Database(tmp_path / "p2_2_aba.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb,
        )
        await store.init()
        r1, _ = await store.add_sticker_bytes(
            _make_png_bytes((70, 140, 210)), description="ABA测试", use_vlm=False
        )
        assert r1 is not None
        await db.execute(
            "UPDATE stickers SET embedding_model = 'legacy-v0' WHERE id = ?",
            (r1.id,),
        )

        task = asyncio.create_task(store.reembed_stale_stickers())
        await started.wait()
        # Flip embedding to NULL while keeping embedding_model == 'legacy-v0' (A->B->A)
        await db.execute("UPDATE stickers SET embedding = NULL WHERE id = ?", (r1.id,))
        gate.set()
        upd, fail = await task
        assert upd == 0 and fail == 0


@pytest.mark.asyncio
async def test_p2_3_failed_lease_released_for_v2_and_expired_lease_auto_recovers(
    tmp_path: Path,
) -> None:
    now_box = [1000.0]
    emb_v1 = _FakeEmbeddingClient(model_tag="model-v1", fail_texts={"失败释放测试"})
    emb_v2 = _FakeEmbeddingClient(model_tag="model-v2")
    async with Database(tmp_path / "p2_3_recover.db") as db:
        cfg = StickerConfig(enabled=True, storage_dir=tmp_path / "stickers")
        store_v1 = StickerStore(
            db, cfg, embedding_client=emb_v1, time_fn=lambda: now_box[0]
        )
        store_v2 = StickerStore(
            db, cfg, embedding_client=emb_v2, time_fn=lambda: now_box[0]
        )
        await store_v1.init()

        r1, _ = await store_v1.add_sticker_bytes(
            _make_png_bytes((11, 99, 188)), description="原1", use_vlm=False
        )
        r2, _ = await store_v1.add_sticker_bytes(
            _make_png_bytes((188, 99, 11)), description="原2", use_vlm=False
        )
        assert r1 is not None and r2 is not None

        # 1) v1 fails -> releases lease -> v2 recovers on first Pass 0 scan!
        u1, st1 = await store_v1.apply_metadata_patch(
            r1.id, patch={"description": "失败释放测试"}
        )
        assert st1 == "applied" and u1 is not None
        assert u1.embedding is None and u1.embedding_model == ""

        # 2) Simulate crashed process leaving an expired lease on r2
        await db.execute(
            "UPDATE stickers SET embedding = NULL, "
            "embedding_model = '__pending__:crashed12345:1050' WHERE id = ?",
            (r2.id,),
        )
        # Before expiry (t=1000), v2 skips r2 but recovers r1
        upd_before, _ = await store_v2.reembed_stale_stickers()
        assert upd_before == 1
        rec1 = await store_v2.get_sticker(r1.id)
        rec2_still = await store_v2.get_sticker(r2.id)
        assert rec1 is not None and rec1.embedding_model == "model-v2:sticker-v2"
        assert rec2_still is not None and rec2_still.embedding is None

        # After expiry (t=1100 > 1050), v2 automatically takes over and recovers r2!
        now_box[0] = 1100.0
        upd_after, _ = await store_v2.reembed_stale_stickers()
        assert upd_after == 1
        rec2_fixed = await store_v2.get_sticker(r2.id)
        assert rec2_fixed is not None
        assert rec2_fixed.embedding is not None
        assert rec2_fixed.embedding_model == "model-v2:sticker-v2"


@pytest.mark.asyncio
async def test_p2_5_external_client_usage_callback_unbound_between_apps(
    tmp_path: Path,
) -> None:
    """Reusing one LLMClient across two WebUI apps never cross-accounts usage."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(AppConfig().model_dump_json(indent=2), encoding="utf-8")

    def _make_openai(sid: int) -> Any:
        content = json.dumps(
            {"items": [{"id": sid, "patch": {"description": "改后"}, "reason": "ok"}]},
            ensure_ascii=False,
        )
        parsed = SimpleNamespace(
            model="fake-llm",
            usage=SimpleNamespace(
                prompt_tokens=10, completion_tokens=5, total_tokens=15
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content, tool_calls=None, reasoning_content=None
                    ),
                    finish_reason="stop",
                )
            ],
            model_dump=lambda mode="json": {"model": "fake-llm", "choices": []},
        )

        async def _create(**_kw: Any) -> Any:
            return parsed

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
            base_url="https://fake.local/v1/",
            close=lambda: asyncio.sleep(0),
        )

    async with (
        Database(tmp_path / "app_a.db") as db_a,
        Database(tmp_path / "app_b.db") as db_b,
    ):
        u_a = UsageStore(db_a)
        u_b = UsageStore(db_b)
        await u_a.init()
        await u_b.init()
        s_a = StickerStore(
            db_a, StickerConfig(enabled=True, storage_dir=tmp_path / "sa")
        )
        s_b = StickerStore(
            db_b, StickerConfig(enabled=True, storage_dir=tmp_path / "sb")
        )
        await s_a.init()
        await s_b.init()
        r_a, _ = await s_a.add_sticker_bytes(
            _make_png_bytes((1, 2, 3)), description="A", use_vlm=False
        )
        r_b, _ = await s_b.add_sticker_bytes(
            _make_png_bytes((4, 5, 6)), description="B", use_vlm=False
        )
        assert r_a is not None and r_b is not None

        shared_llm = LLMClient(
            LLMConfig(api_key="k", base_url="https://fake.local/v1", model="fake-llm"),
            openai_client=_make_openai(r_a.id),
        )
        try:
            app_a = create_webui_app(
                WebUIConfig(auth_token="tok"),
                config_path=cfg_path,
                sticker_store=s_a,
                usage_store=u_a,
                llm_client=shared_llm,
            )
            async with app_a.test_app() as ta:
                res_a = await ta.test_client().post(
                    "/api/stickers/ai/preview",
                    headers={"Authorization": "Bearer tok"},
                    json={"ids": [r_a.id], "instruction": "改A", "vision": False},
                )
                assert res_a.status_code == 200
            # App A exited -> callback must be unbound back to None
            assert shared_llm._usage_callback is None

            app_b = create_webui_app(
                WebUIConfig(auth_token="tok"),
                config_path=cfg_path,
                sticker_store=s_b,
                usage_store=u_b,
                llm_client=shared_llm,
            )
            async with app_b.test_app() as tb:
                res_b = await tb.test_client().post(
                    "/api/stickers/ai/preview",
                    headers={"Authorization": "Bearer tok"},
                    json={"ids": [r_b.id], "instruction": "改B", "vision": False},
                )
                assert res_b.status_code == 200
            assert shared_llm._usage_callback is None

            snap_a = await u_a.query_summary(window="all")
            snap_b = await u_b.query_summary(window="all")
            assert snap_a["totals"]["request_count"] == 1
            assert snap_b["totals"]["request_count"] == 1
        finally:
            await shared_llm.close()


@pytest.mark.asyncio
async def test_p1_3_foreground_cas_rejects_slow_v1_over_v2_and_allows_category_edit(
    tmp_path: Path,
) -> None:
    started_v1 = asyncio.Event()
    gate_v1 = asyncio.Event()
    emb_v1 = _FakeEmbeddingClient(
        model_tag="model-v1",
        delay_by_substring={"共享描述": gate_v1},
        started_by_substring={"共享描述": started_v1},
    )
    async with Database(tmp_path / "cas_v1_v2.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
            embedding_client=emb_v1,
        )
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png_bytes((20, 80, 140)),
            description="旧描述",
            category="old",
            use_vlm=False,
        )
        assert rec is not None

        # Start slow foreground edit with v1 embedder
        task_v1 = asyncio.create_task(
            store.apply_metadata_patch(rec.id, patch={"description": "共享描述"})
        )
        await started_v1.wait()

        # Simulate another worker writing newer v2 vector while v1 is in flight
        v2_blob = _FakeEmbeddingClient._vec_for("v2-vector")
        await db.execute(
            "UPDATE stickers SET embedding = ?, embedding_model = ? WHERE id = ?",
            (v2_blob, "model-v2:sticker-v2", rec.id),
        )
        gate_v1.set()
        returned_rec, st = await task_v1
        assert st == "applied"
        # CAS must reject stale v1 overwrite AND return fresh DB snapshot (v2)
        assert returned_rec is not None
        assert returned_rec.embedding == v2_blob
        assert returned_rec.embedding_model == "model-v2:sticker-v2"

        # Now test P2-1: concurrent category-only edit does NOT discard in-flight vector
        started_cat = asyncio.Event()
        gate_cat = asyncio.Event()
        emb_v1.delay_by_substring = {"分类并发描述": gate_cat}
        emb_v1.started_by_substring = {"分类并发描述": started_cat}
        task_cat = asyncio.create_task(
            store.apply_metadata_patch(rec.id, patch={"description": "分类并发描述"})
        )
        await started_cat.wait()
        await store.apply_metadata_patch(rec.id, patch={"category": "new_cat"})
        gate_cat.set()
        res_cat, _ = await task_cat
        assert res_cat is not None
        assert res_cat.category == "new_cat"
        assert res_cat.embedding == _FakeEmbeddingClient._vec_for("分类并发描述")


@pytest.mark.asyncio
async def test_p2_8_missing_id_or_missing_patch_is_error_not_unchanged(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "p2_8.db") as db:
        store = StickerStore(
            db,
            StickerConfig(enabled=True, storage_dir=tmp_path / "stickers"),
        )
        await store.init()
        r1, _ = await store.add_sticker_bytes(
            _make_png_bytes((3, 9, 27)), description="图一", use_vlm=False
        )
        r2, _ = await store.add_sticker_bytes(
            _make_png_bytes((90, 30, 10)), description="图二", use_vlm=False
        )
        assert r1 is not None and r2 is not None

        # r1 missing "patch" key; r2 completely omitted by LLM
        llm = _FakeLLMClient(
            [json.dumps({"items": [{"id": r1.id, "reason": "缺patch"}]})]
        )
        editor = StickerAIEditor(store, llm_client=llm)
        res = await editor.preview_edits(
            ids=[r1.id, r2.id], instruction="测试缺失校验", vision=False
        )
        assert res.items == []
        err_ids = {e.id for e in res.errors}
        assert err_ids == {r1.id, r2.id}
