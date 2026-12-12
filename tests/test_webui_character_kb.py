"""Tests for Character KB WebUI API endpoints and static asset regressions (PR #69)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from spectra.character_detective import DetectiveOutcome, DetectiveRequest
from spectra.character_kb import CharacterKB, CharacterRecord
from spectra.config import AppConfig, WebUIConfig
from spectra.db import Database
from spectra.wd_tagger import WdTagResult
from spectra.webui import create_webui_app


def _write_test_config(tmp_path: Path, *, db_path: Path) -> Path:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    data = cfg.model_dump(mode="json")
    data["db"]["path"] = str(db_path)
    data["vision"]["wd_tagger_enabled"] = True
    data["vision"]["wd_model_repo"] = "SmilingWolf/wd-swinv2-tagger-v3"
    data["vision"]["wd_char_threshold"] = 0.85
    data["vision"]["character_kb_enabled"] = True
    data["vision"]["detective_enabled"] = True
    data["vision"]["detective_auto_enqueue"] = True
    data["vision"]["detective_daily_limit"] = 15
    cfg_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return cfg_path


class _MockWdTagger:
    def __init__(self, result: WdTagResult | None) -> None:
        self._result = result
        self.calls: int = 0

    async def predict(self, raw_bytes: bytes) -> WdTagResult | None:
        self.calls += 1
        return self._result


class _MockDetective:
    def __init__(self, outcome: DetectiveOutcome) -> None:
        self._outcome = outcome
        self.requests: list[DetectiveRequest] = []

    async def investigate(
        self,
        request: DetectiveRequest,
        *,
        force: bool = False,
    ) -> DetectiveOutcome:
        self.requests.append(request)
        return self._outcome


@pytest.mark.asyncio
async def test_character_kb_auth_required_on_all_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "spectra.db"
    cfg_path = _write_test_config(tmp_path, db_path=db_path)
    app = create_webui_app(
        WebUIConfig(auth_token="secret-token-123"),
        config_path=cfg_path,
    )
    async with app.test_app():
        client = app.test_client()
        sha = "a" * 64
        checks = [
            ("GET", "/api/character-kb", None),
            ("GET", "/api/character-kb/shiroko", None),
            ("POST", "/api/character-kb", {"name": "白子"}),
            ("PUT", "/api/character-kb/shiroko", {"name": "白子"}),
            ("POST", "/api/character-kb/shiroko/status", {"status": "active"}),
            ("DELETE", "/api/character-kb/shiroko", None),
            (
                "POST",
                "/api/character-kb/investigate",
                {"sha256": sha, "mode": "preview"},
            ),
        ]
        for method, path, body in checks:
            if method == "GET":
                resp = await client.get(path)
            elif method == "POST":
                resp = await client.post(path, json=body)
            elif method == "PUT":
                resp = await client.put(path, json=body)
            elif method == "DELETE":
                resp = await client.delete(path)
            else:
                raise AssertionError(method)
            assert resp.status_code == 401, f"{method} {path} expected 401"


@pytest.mark.asyncio
async def test_character_kb_crud_filters_and_standalone_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "spectra.db"
    cfg_path = _write_test_config(tmp_path, db_path=db_path)
    app = create_webui_app(
        WebUIConfig(auth_token="tok-crud"),
        config_path=cfg_path,
    )
    headers = {"Authorization": "Bearer tok-crud"}
    valid_sha = "0123456789abcdef" * 4

    async with app.test_app():
        client = app.test_client()

        # Empty initial list + pipeline config metadata
        res = await client.get("/api/character-kb", headers=headers)
        assert res.status_code == 200
        data = await res.get_json()
        assert data["characters"] == []
        assert data["total"] == 0
        assert data["stats"]["total"] == 0
        assert data["pipeline"] == {
            "wd_tagger_enabled": True,
            "wd_model_repo": "SmilingWolf/wd-swinv2-tagger-v3",
            "wd_char_threshold": 0.85,
            "character_kb_enabled": True,
            "detective_enabled": True,
            "detective_auto_enqueue": True,
            "detective_daily_limit": 15,
        }

        # Create character (201) with normalization
        create_res = await client.post(
            "/api/character-kb",
            headers=headers,
            json={
                "id": "shiroko_ba",
                "name": "  白子  ",
                "aliases": ["砂狼白子", "Shiroko", "砂狼白子"],
                "work": "蔚蓝档案",
                "wd_tag": "Shiroko (Blue Archive)",
                "core_wd_tags": ["Grey Hair", "wolf-ears", "halo", "grey_hair"],
                "traits": {
                    "hair": "银灰短发",
                    "eyes": "浅蓝瞳",
                    "ears_or_horns": "灰色狼耳+双环光环",
                    "must_match": ["灰色狼耳", "浅蓝双环光环"],
                    "anti_confusion": ["非黑子（无黑色光环）"],
                },
                "lore_and_memes": "阿拜多斯银行劫匪",
                "source": "manual",
                "sample_sha256": valid_sha,
                "status": "active",
            },
        )
        assert create_res.status_code == 201
        created = await create_res.get_json()
        assert created["id"] == "shiroko_ba"
        assert created["name"] == "白子"
        assert created["aliases"] == ["砂狼白子", "Shiroko"]
        assert created["wd_tag"] == "shiroko_(blue_archive)"
        assert created["core_wd_tags"] == ["grey_hair", "wolf_ears", "halo"]
        assert created["sample_sha256"] == valid_sha
        assert created["traits"]["must_match"] == ["灰色狼耳", "浅蓝双环光环"]
        assert created["traits"]["anti_confusion"] == ["非黑子（无黑色光环）"]

        # Create a second pending detective character
        create2 = await client.post(
            "/api/character-kb",
            headers=headers,
            json={
                "name": "芙莉莲",
                "work": "葬送的芙莉莲",
                "core_wd_tags": ["white_hair", "pointy_ears", "twintails"],
                "source": "detective_auto",
                "status": "pending_review",
            },
        )
        assert create2.status_code == 201
        created2 = await create2.get_json()
        frieren_id = created2["id"]

        # Get single item + 404
        get_res = await client.get("/api/character-kb/shiroko_ba", headers=headers)
        assert get_res.status_code == 200
        assert (await get_res.get_json())["name"] == "白子"
        miss_res = await client.get("/api/character-kb/does_not_exist", headers=headers)
        assert miss_res.status_code == 404

        # Filter by status, source, and q
        st_res = await client.get(
            "/api/character-kb?status=pending_review", headers=headers
        )
        assert st_res.status_code == 200
        st_data = await st_res.get_json()
        assert st_data["total"] == 1
        assert st_data["characters"][0]["id"] == frieren_id
        assert st_data["stats"]["total"] == 2
        assert st_data["stats"]["by_status"]["pending_review"] == 1

        src_res = await client.get(
            "/api/character-kb?source=detective_auto", headers=headers
        )
        assert (await src_res.get_json())["total"] == 1

        q_res = await client.get("/api/character-kb?q=wolf_ears", headers=headers)
        q_data = await q_res.get_json()
        assert q_data["total"] == 1
        assert q_data["characters"][0]["id"] == "shiroko_ba"

        # PUT update (including clearing sample_sha256)
        put_res = await client.put(
            "/api/character-kb/shiroko_ba",
            headers=headers,
            json={
                "name": "砂狼白子",
                "sample_sha256": "",
                "lore_and_memes": "骑行社团长",
            },
        )
        assert put_res.status_code == 200
        updated = await put_res.get_json()
        assert updated["name"] == "砂狼白子"
        assert updated["sample_sha256"] == ""
        assert updated["lore_and_memes"] == "骑行社团长"

        put_404 = await client.put(
            "/api/character-kb/nonexistent",
            headers=headers,
            json={"name": "测试"},
        )
        assert put_404.status_code == 404

        # Quick status toggle
        status_res = await client.post(
            f"/api/character-kb/{frieren_id}/status",
            headers=headers,
            json={"status": "active"},
        )
        assert status_res.status_code == 200
        assert (await status_res.get_json())["status"] == "active"

        bad_status = await client.post(
            f"/api/character-kb/{frieren_id}/status",
            headers=headers,
            json={"status": "archived"},
        )
        assert bad_status.status_code == 400

        miss_status = await client.post(
            "/api/character-kb/no_such_id/status",
            headers=headers,
            json={"status": "disabled"},
        )
        assert miss_status.status_code == 404

        # Delete
        del_res = await client.delete(
            f"/api/character-kb/{frieren_id}", headers=headers
        )
        assert del_res.status_code == 200
        assert (await del_res.get_json())["deleted"] is True

        del_again = await client.delete(
            f"/api/character-kb/{frieren_id}", headers=headers
        )
        assert del_again.status_code == 404


@pytest.mark.asyncio
async def test_character_kb_validation_rejects_bad_sha256_and_inputs(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "spectra.db"
    cfg_path = _write_test_config(tmp_path, db_path=db_path)
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    async with app.test_app():
        client = app.test_client()

        # Empty name -> 400
        r1 = await client.post("/api/character-kb", json={"name": "   "})
        assert r1.status_code == 400

        # Invalid status / source -> 400
        r2 = await client.post(
            "/api/character-kb", json={"name": "测试", "status": "unknown"}
        )
        assert r2.status_code == 400
        r3 = await client.post(
            "/api/character-kb", json={"name": "测试", "source": "scraper"}
        )
        assert r3.status_code == 400

        # Path traversal & uppercase & short sha256 -> 400
        for bad_sha in (
            "../../etc/passwd",
            "A" * 64,
            "abc123",
            "g" * 64,
        ):
            r = await client.post(
                "/api/character-kb",
                json={"name": "测试", "sample_sha256": bad_sha},
            )
            assert r.status_code == 400, f"Expected 400 for sample_sha256={bad_sha!r}"

            inv = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": bad_sha, "mode": "preview"},
            )
            assert inv.status_code == 400, (
                f"Expected 400 for investigate sha={bad_sha!r}"
            )


@pytest.mark.asyncio
async def test_character_kb_investigate_preview_and_detective(tmp_path: Path) -> None:
    db_path = tmp_path / "spectra.db"
    cfg_path = _write_test_config(tmp_path, db_path=db_path)
    media_dir = tmp_path / "media_cache"
    media_dir.mkdir(parents=True, exist_ok=True)
    img_bytes = b"\x89PNG\r\n\x1a\nfakepngbytes"
    sha = hashlib.sha256(img_bytes).hexdigest()
    (media_dir / f"{sha}.png").write_bytes(img_bytes)

    db = Database(db_path)
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()
        await kb.upsert_character(
            char_id="shiroko",
            name="白子",
            work="蔚蓝档案",
            wd_tag="shiroko_(blue_archive)",
            core_wd_tags=["grey_hair", "wolf_ears", "halo", "blue_eyes"],
            traits={"hair": "银灰短发", "must_match": ["狼耳", "双环光环"]},
            status="active",
        )

        # 1) Preview without wd_tagger -> friendly 200
        app_no_wd = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            character_kb=kb,
            media_cache_dir=media_dir,
        )
        async with app_no_wd.test_app():
            client = app_no_wd.test_client()
            res = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": sha, "mode": "preview"},
            )
            assert res.status_code == 200
            body = await res.get_json()
            assert body["wd_available"] is False
            assert body["kb_candidates"] == []
            assert body["message"]

            # Detective when not configured -> 400
            res_det = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": sha, "mode": "detective"},
            )
            assert res_det.status_code == 400

            # Missing media file -> 404
            res_404 = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": "b" * 64, "mode": "preview"},
            )
            assert res_404.status_code == 404

        # 2) Preview + Detective with mocks
        mock_wd = _MockWdTagger(
            WdTagResult(
                is_anime_character=True,
                top_character="shiroko_(blue_archive)",
                top_character_prob=0.93,
                top_characters=[("shiroko_(blue_archive)", 0.93)],
                general_tags={
                    "1girl": 0.99,
                    "grey_hair": 0.95,
                    "wolf_ears": 0.91,
                    "halo": 0.88,
                },
                infer_ms=18.4,
            )
        )
        saved_rec = CharacterRecord(
            id="hoshino_ba",
            name="星野",
            aliases=("小鸟游星野",),
            work="蔚蓝档案",
            wd_tag="hoshino_(blue_archive)",
            core_wd_tags=("pink_hair", "heterochromia", "halo"),
            traits={"hair": "粉色长发", "eyes": "异色瞳"},
            source="detective_auto",
            sample_sha256=sha,
            status="pending_review",
        )
        mock_det = _MockDetective(
            DetectiveOutcome(
                status="saved",
                reason="verified_and_saved:pending_review",
                character=saved_rec,
                extracted_features={"hair": "粉色长发"},
                search_queries=("蔚蓝档案 粉发 异色瞳",),
                search_hits=2,
                verified_evidence=("粉色长发", "异色瞳", "粉色光环"),
            )
        )
        app_live = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            character_kb=kb,
            wd_tagger=mock_wd,  # type: ignore[arg-type]
            character_detective=mock_det,  # type: ignore[arg-type]
            media_cache_dir=media_dir,
        )
        async with app_live.test_app():
            client = app_live.test_client()

            # Preview mode
            prev_res = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": sha, "mode": "preview", "recent_works": ["蔚蓝档案"]},
            )
            assert prev_res.status_code == 200
            prev_data = await prev_res.get_json()
            assert prev_data["wd_available"] is True
            assert prev_data["wd_result"]["top_character"] == "shiroko_(blue_archive)"
            assert prev_data["direct_match"]["id"] == "shiroko"
            assert len(prev_data["kb_candidates"]) == 1
            assert prev_data["kb_candidates"][0]["character"]["id"] == "shiroko"
            assert set(prev_data["kb_candidates"][0]["matched_tags"]) >= {
                "grey_hair",
                "wolf_ears",
                "halo",
            }

            # Detective mode
            det_res = await client.post(
                "/api/character-kb/investigate",
                json={
                    "sha256": sha,
                    "mode": "detective",
                    "recent_works": ["蔚蓝档案"],
                    "hint": "大叔",
                },
            )
            assert det_res.status_code == 200
            det_data = await det_res.get_json()
            assert det_data["outcome"]["status"] == "saved"
            assert det_data["outcome"]["search_hits"] == 2
            assert det_data["character"]["id"] == "hoshino_ba"
            assert len(mock_det.requests) == 1
            assert mock_det.requests[0].recent_works == ("蔚蓝档案",)
            assert mock_det.requests[0].hint == "大叔"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_static_assets_csp_and_security_regressions(tmp_path: Path) -> None:
    db_path = tmp_path / "spectra.db"
    cfg_path = _write_test_config(tmp_path, db_path=db_path)
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    async with app.test_app():
        client = app.test_client()

        idx = await client.get("/")
        assert idx.status_code == 200
        csp = idx.headers.get("Content-Security-Policy", "")
        assert "script-src 'self'" in csp
        assert "img-src 'self' blob: data:" in csp
        assert "object-src 'none'" in csp

        html_text = await idx.get_data(as_text=True)
        assert 'id="mode-character-kb"' in html_text
        assert 'data-page="character-kb"' in html_text
        assert 'id="page-character-kb"' in html_text
        assert 'id="charkb-modal"' in html_text
        assert 'id="charkb-investigate-modal"' in html_text
        # Zero inline event handlers or inline <script> blocks
        assert not re.search(r"\bon(?:click|change|input|submit)=", html_text, re.I)
        for script_tag in re.findall(r"<script\b[^>]*>", html_text, re.I):
            assert 'src="' in script_tag, f"Inline script found: {script_tag}"

        js_res = await client.get("/static/webui.js")
        assert js_res.status_code == 200
        js_text = await js_res.get_data(as_text=True)
        assert "innerHTML" not in js_text
        assert "outerHTML" not in js_text
        assert "insertAdjacentHTML" not in js_text
        assert not re.search(r"\bres\.json\s*\(", js_text)
        assert "loadCharacterKb" in js_text
        assert "bindMediaImgSrc" in js_text
        assert "img.isConnected && container.contains(img)" in js_text
        assert "state.charKbError" in js_text


def test_webui_does_not_access_character_kb_private_db() -> None:
    webui_py = Path(__file__).resolve().parents[1] / "spectra" / "webui.py"
    assert "kb._db" not in webui_py.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_preview_gating_threshold_and_non_anime_and_put_cache_sync(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "spectra.db"
    cfg_path = _write_test_config(tmp_path, db_path=db_path)
    media_dir = tmp_path / "media_cache"
    media_dir.mkdir(parents=True, exist_ok=True)
    img_bytes = b"\x89PNG\r\n\x1a\ngatingtest"
    sha = hashlib.sha256(img_bytes).hexdigest()
    (media_dir / f"{sha}.png").write_bytes(img_bytes)

    db = Database(db_path)
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()
        await kb.upsert_character(
            char_id="shiroko",
            name="白子",
            work="蔚蓝档案",
            wd_tag="shiroko_(blue_archive)",
            core_wd_tags=["grey_hair", "wolf_ears", "halo"],
            sample_sha256=sha,
            status="active",
        )

        # 1) Low-confidence top_character (<= wd_char_threshold=0.85) must NOT
        #    report direct_match, while still returning recall kb_candidates.
        low_conf_wd = _MockWdTagger(
            WdTagResult(
                is_anime_character=True,
                top_character="shiroko_(blue_archive)",
                top_character_prob=0.85,
                top_characters=[("shiroko_(blue_archive)", 0.85)],
                general_tags={
                    "1girl": 0.99,
                    "grey_hair": 0.95,
                    "wolf_ears": 0.91,
                    "halo": 0.88,
                },
                infer_ms=11.0,
            )
        )
        app_low = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            character_kb=kb,
            wd_tagger=low_conf_wd,  # type: ignore[arg-type]
            media_cache_dir=media_dir,
        )
        async with app_low.test_app():
            client = app_low.test_client()
            res = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": sha, "mode": "preview"},
            )
            assert res.status_code == 200
            body = await res.get_json()
            assert body["direct_match"] is None
            assert len(body["kb_candidates"]) == 1
            assert body["kb_candidates"][0]["character"]["id"] == "shiroko"

            # PUT clearing sample_sha256 must refresh CharacterKB._active_cache
            put_res = await client.put(
                "/api/character-kb/shiroko",
                json={"sample_sha256": ""},
            )
            assert put_res.status_code == 200
            assert (await put_res.get_json())["sample_sha256"] == ""
            recalled = await kb.recall_candidates(
                {"grey_hair": 0.95, "wolf_ears": 0.91, "halo": 0.88}
            )
            assert len(recalled) == 1
            assert recalled[0].character.sample_sha256 == ""

        # 2) Non-anime image (is_anime_character=False) must skip direct_match
        #    AND skip recall_candidates.
        non_anime_wd = _MockWdTagger(
            WdTagResult(
                is_anime_character=False,
                top_character="shiroko_(blue_archive)",
                top_character_prob=0.99,
                top_characters=[("shiroko_(blue_archive)", 0.99)],
                general_tags={
                    "no_humans": 0.95,
                    "grey_hair": 0.95,
                    "wolf_ears": 0.91,
                    "halo": 0.88,
                },
                infer_ms=9.5,
            )
        )
        app_non_anime = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            character_kb=kb,
            wd_tagger=non_anime_wd,  # type: ignore[arg-type]
            media_cache_dir=media_dir,
        )
        async with app_non_anime.test_app():
            client = app_non_anime.test_client()
            res = await client.post(
                "/api/character-kb/investigate",
                json={"sha256": sha, "mode": "preview"},
            )
            assert res.status_code == 200
            body = await res.get_json()
            assert body["direct_match"] is None
            assert body["kb_candidates"] == []
    finally:
        await db.close()
