"""End-to-end unit tests for the refactored vision character pipeline & detective."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image

from spectra.character_detective import CharacterDetective, DetectiveRequest
from spectra.character_kb import CharacterKB
from spectra.config import VisionConfig, WebSearchConfig
from spectra.db import Database
from spectra.model_transport import OpenAIChatTransport
from spectra.providers import resolve_openai_compat
from spectra.vision import ImageCaptioner, ImageCaptionResult
from spectra.wd_tagger import WdTagResult
from spectra.web_search import WebSearchToolkit


def _sample_image_bytes(color: tuple[int, int, int] = (200, 100, 150)) -> bytes:
    img = Image.new("RGB", (64, 64), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _data_uri(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


class _FakeWdTagger:
    def __init__(self, result: WdTagResult | None) -> None:
        self.result = result
        self.calls: int = 0

    async def predict(self, raw_bytes: bytes) -> WdTagResult | None:
        self.calls += 1
        return self.result


class _FakeOpenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or []
        content = messages[0]["content"]
        prompt_text = next(
            (
                p["text"]
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ),
            "",
        )
        self.prompts.append(prompt_text)
        text = (
            self._responses.pop(0)
            if self._responses
            else '{"category":"other","summary":"ok","ocr_text":""}'
        )
        return SimpleNamespace(
            model=kwargs.get("model", "test-vlm"),
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        )

    async def close(self) -> None:
        return None


def test_format_tag_with_and_without_character() -> None:
    plain = ImageCaptionResult(
        category="sticker", summary="猫猫流泪", ocr_text="裂开了"
    )
    assert plain.format_tag() == "[表情包: 猫猫流泪（配字：裂开了）]"

    with_char = ImageCaptionResult(
        category="sticker",
        summary="一脸严肃说教",
        ocr_text="有罪",
        character_name="四季映姬",
        character_work="东方Project",
    )
    assert (
        with_char.format_tag()
        == "[表情包(四季映姬·东方Project): 一脸严肃说教（配字：有罪）]"
    )

    nsfw_char = ImageCaptionResult(
        category="nsfw",
        summary="海边泳装插画",
        character_name="樱羽艾玛",
        character_work="魔法少女的魔女审判",
    )
    assert nsfw_char.format_tag(nsfw_mode="placeholder") == "[擦边/色图]"
    assert (
        nsfw_char.format_tag(nsfw_mode="sanitized")
        == "[擦边/色图(樱羽艾玛·魔法少女的魔女审判): 海边泳装插画]"
    )


@pytest.mark.asyncio
async def test_vision_pipeline_branch_a_non_anime() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()
        wd = _FakeWdTagger(
            WdTagResult(
                is_anime_character=False,
                top_character=None,
                top_character_prob=0.0,
                general_tags={"no_humans": 0.92},
            )
        )
        oai = _FakeOpenAIClient(
            ['{"category":"other","summary":"一张终端报错截图","ocr_text":"KeyError"}']
        )
        cap = ImageCaptioner(
            db,
            VisionConfig(enabled=True, api_key="sk-test", wd_tagger_enabled=True),
            openai_client=oai,  # type: ignore[arg-type]
            wd_tagger=wd,  # type: ignore[arg-type]
            character_kb=kb,
        )
        await cap.init()
        res = await cap.analyze_inbound_image(_data_uri(_sample_image_bytes()))
        assert res is not None
        assert res.character_name == ""
        assert "严禁瞎猜" in oai.prompts[0]
        assert len(oai.prompts) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_vision_pipeline_branch_b_wd_direct_and_cache() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()
        await kb.upsert_character(
            char_id="shiki_eiki",
            name="四季映姬",
            work="东方Project",
            wd_tag="shiki_eiki",
            core_wd_tags=["green_hair", "green_eyes", "hat"],
            lore_and_memes="爱说教的阎魔大人",
        )
        wd = _FakeWdTagger(
            WdTagResult(
                is_anime_character=True,
                top_character="shiki_eiki",
                top_character_prob=0.94,
                top_characters=[("shiki_eiki", 0.94)],
                general_tags={"1girl": 0.99, "green_hair": 0.92, "hat": 0.88},
            )
        )
        oai = _FakeOpenAIClient(
            [
                '{"category":"sticker","summary":"四季映姬一脸严肃地竖起手指说教","ocr_text":"反思一下"}'
            ]
        )
        cap = ImageCaptioner(
            db,
            VisionConfig(
                enabled=True,
                api_key="sk-test",
                wd_tagger_enabled=True,
                wd_char_threshold=0.85,
            ),
            openai_client=oai,  # type: ignore[arg-type]
            wd_tagger=wd,  # type: ignore[arg-type]
            character_kb=kb,
        )
        await cap.init()
        uri = _data_uri(_sample_image_bytes((10, 180, 90)))
        res = await cap.analyze_inbound_image(uri)
        assert res is not None
        assert res.character_name == "四季映姬"
        assert res.character_work == "东方Project"
        assert res.character_source == "wd_direct"
        assert res.format_tag().startswith("[表情包(四季映姬·东方Project):")
        assert "四季映姬" in oai.prompts[0]
        assert "爱说教的阎魔大人" in oai.prompts[0]

        rec = await kb.get_character("shiki_eiki")
        assert rec is not None and rec.hit_count == 1

        # Second call hits SQLite cache without calling VLM again
        res_cached = await cap.analyze_inbound_image(uri)
        assert res_cached is not None
        assert res_cached.character_name == "四季映姬"
        assert res_cached.character_source == "wd_direct"
        assert len(oai.prompts) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_vision_pipeline_branch_c_checklist_match_and_veto_and_detective() -> (
    None
):
    db = Database(":memory:")
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()
        await kb.upsert_character(
            char_id="sakuraba_ema",
            name="樱羽艾玛",
            work="魔法少女的魔女审判",
            core_wd_tags=["white_hair", "pink_eyes", "beret", "hair_flower"],
            traits={
                "hair": "白发",
                "eyes": "粉瞳",
                "headwear": "贝雷帽与发花",
                "must_match": ["白发", "粉瞳", "贝雷帽"],
            },
        )

        # Case 1: Checklist passes in a single VLM call
        wd_ema = _FakeWdTagger(
            WdTagResult(
                is_anime_character=True,
                top_character=None,
                top_character_prob=0.10,
                general_tags={
                    "1girl": 0.98,
                    "white_hair": 0.91,
                    "pink_eyes": 0.87,
                    "beret": 0.85,
                },
            )
        )
        vlm_match_json = json.dumps(
            {
                "category": "sticker",
                "summary": "白发少女戴贝雷帽露出一脸震惊表情",
                "ocr_text": "啊？",
                "checklist": [
                    {
                        "candidate_id": "sakuraba_ema",
                        "checks": [
                            {
                                "trait": "白发",
                                "verdict": "match",
                                "evidence": "白色长发",
                            },
                            {
                                "trait": "粉瞳",
                                "verdict": "match",
                                "evidence": "粉色眼睛",
                            },
                            {
                                "trait": "贝雷帽",
                                "verdict": "match",
                                "evidence": "头戴贝雷帽",
                            },
                        ],
                        "anti_confusion_triggered": False,
                        "anti_confusion_reason": "",
                    }
                ],
            },
            ensure_ascii=False,
        )
        oai_match = _FakeOpenAIClient([vlm_match_json])
        cap = ImageCaptioner(
            db,
            VisionConfig(enabled=True, api_key="sk-test", wd_tagger_enabled=True),
            openai_client=oai_match,  # type: ignore[arg-type]
            wd_tagger=wd_ema,  # type: ignore[arg-type]
            character_kb=kb,
        )
        await cap.init()
        res1 = await cap.analyze_inbound_image(
            _data_uri(_sample_image_bytes((240, 220, 230)))
        )
        assert res1 is not None
        assert res1.character_name == "樱羽艾玛"
        assert res1.character_work == "魔法少女的魔女审判"
        assert res1.character_source == "kb_checklist"
        assert res1.checklist_debug is not None
        assert res1.checklist_debug["status"] == "matched"
        assert len(oai_match.prompts) == 1
        # P1-3: Branch C prompt must strictly forbid writing candidate names in summary
        assert "summary 中严禁写入任何候选角色名或作品名" in oai_match.prompts[0]

        # Case 2: Checklist has 1 hard mismatch -> vetoed & detective enqueued!
        enqueued: list[DetectiveRequest] = []

        class _FakeDetective:
            def enqueue(self, req: DetectiveRequest) -> bool:
                enqueued.append(req)
                return True

        vlm_veto_json = json.dumps(
            {
                "category": "sticker",
                "summary": "白发蓝瞳戴贝雷帽的少女歪头疑惑",
                "ocr_text": "",
                "checklist": [
                    {
                        "candidate_id": "sakuraba_ema",
                        "checks": [
                            {"trait": "白发", "verdict": "match", "evidence": "白发"},
                            {
                                "trait": "粉瞳",
                                "verdict": "mismatch",
                                "evidence": "明显是蓝瞳",
                            },
                            {
                                "trait": "贝雷帽",
                                "verdict": "match",
                                "evidence": "贝雷帽",
                            },
                        ],
                        "anti_confusion_triggered": False,
                        "anti_confusion_reason": "",
                    }
                ],
            },
            ensure_ascii=False,
        )
        oai_veto = _FakeOpenAIClient([vlm_veto_json])
        cap2 = ImageCaptioner(
            db,
            VisionConfig(
                enabled=True,
                api_key="sk-test",
                wd_tagger_enabled=True,
                detective_enabled=True,
                detective_auto_enqueue=True,
            ),
            openai_client=oai_veto,  # type: ignore[arg-type]
            wd_tagger=wd_ema,  # type: ignore[arg-type]
            character_kb=kb,
            character_detective=_FakeDetective(),  # type: ignore[arg-type]
        )
        res2 = await cap2.analyze_inbound_image(
            _data_uri(_sample_image_bytes((100, 150, 240)))
        )
        assert res2 is not None
        assert res2.character_name == ""
        assert res2.checklist_debug is not None
        assert res2.checklist_debug["status"] == "rejected"
        assert len(enqueued) == 1

        # Case 3: KB update bumps revision -> bypasses stale cache
        old_hash = cap2._typed_prompt_hash()
        await kb.upsert_character(
            char_id="new_char",
            name="新角色",
            core_wd_tags=["blue_hair", "glasses"],
        )
        assert cap2._typed_prompt_hash() != old_hash
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_web_search_toolkit_search_and_character_detective() -> None:
    # 1. WebSearchToolkit.search() with mocked Tavily transport
    def _tavily_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "樱羽艾玛 - 魔法少女的魔女审判 Wiki",
                        "url": "https://example.com/ema",
                        "content": (
                            "樱羽艾玛，白发粉瞳，戴贝雷帽与发花，"
                            "魔法少女的魔女审判角色。"
                        ),
                    }
                ]
            },
        )

    ws_client = httpx.AsyncClient(transport=httpx.MockTransport(_tavily_handler))
    ws = WebSearchToolkit(
        WebSearchConfig(enabled=True, provider="tavily", tavily_keys=["tvly-test"]),
        http_client=ws_client,
    )
    search_out = await ws.search("白发 粉瞳 贝雷帽 动漫角色", max_results=3)
    assert "樱羽艾玛" in search_out

    ws_disabled = WebSearchToolkit(WebSearchConfig(enabled=False))
    assert await ws_disabled.search("anything") == ""

    # 2. CharacterDetective 3-step investigate(): verified save vs rejected
    db = Database(":memory:")
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()

        step_responses = [
            # Step 1 extract
            json.dumps(
                {
                    "hair": "白色长发",
                    "eyes": "粉色眼睛",
                    "headwear": "贝雷帽与发花",
                    "search_queries": ["白发 粉瞳 贝雷帽 魔法少女的魔女审判"],
                },
                ensure_ascii=False,
            ),
            # Step 3 verify (valid: 3+ visual evidences, 0 contradictions)
            json.dumps(
                {
                    "verified": True,
                    "reason": "三项硬视觉特征吻合且无矛盾",
                    "matched_visual_evidence": ["白色长发", "粉色瞳孔", "贝雷帽配发花"],
                    "contradictions": [],
                    "character": {
                        "id": "sakuraba_ema",
                        "name": "樱羽艾玛",
                        "aliases": ["艾玛"],
                        "work": "魔法少女的魔女审判",
                        "wd_tag": "",
                        "core_wd_tags": [
                            "white_hair",
                            "pink_eyes",
                            "beret",
                            "hair_flower",
                        ],
                        "traits": {
                            "hair": "白色长发",
                            "eyes": "粉色眼睛",
                            "headwear": "贝雷帽与发花",
                            "must_match": ["白发", "粉瞳", "贝雷帽"],
                        },
                        "lore_and_memes": "魔女审判角色",
                    },
                },
                ensure_ascii=False,
            ),
            # Second investigation: Step 1
            json.dumps({"hair": "黑发", "search_queries": ["黑发角色"]}),
            # Second investigation: Step 3 with contradiction -> must reject!
            json.dumps(
                {
                    "verified": True,
                    "reason": "看起来像某角色",
                    "matched_visual_evidence": ["黑发", "制服", "短发"],
                    "contradictions": ["瞳色明显不符"],
                    "character": {"id": "bad_char", "name": "污染角色"},
                },
                ensure_ascii=False,
            ),
        ]

        def _llm_handler(request: httpx.Request) -> httpx.Response:
            content = step_responses.pop(0)
            return httpx.Response(
                200,
                json={
                    "model": "detective-vlm",
                    "choices": [
                        {"message": {"content": content}, "finish_reason": "stop"}
                    ],
                },
            )

        llm_client = httpx.AsyncClient(transport=httpx.MockTransport(_llm_handler))
        vcfg = VisionConfig(
            enabled=True,
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            model="detective-vlm",
            detective_enabled=True,
            detective_auto_approve=False,
            detective_daily_limit=2,
        )
        transport = OpenAIChatTransport(
            profile=resolve_openai_compat(base_url=vcfg.base_url, model=vcfg.model),
            model=vcfg.model,
            api_key=vcfg.api_key,
            http_client=llm_client,
        )
        detective = CharacterDetective(
            vcfg,
            kb,
            web_search=ws,
            transport=transport,
        )
        raw = _sample_image_bytes()
        sha = hashlib.sha256(raw).hexdigest()

        out1 = await detective.investigate(
            DetectiveRequest(
                sha256=sha,
                raw_bytes=raw,
                wd_general_tags={"white_hair": 0.9, "pink_eyes": 0.85, "beret": 0.8},
            )
        )
        assert out1.status == "saved"
        assert out1.character is not None
        assert out1.character.id == "sakuraba_ema"
        assert out1.character.status == "pending_review"
        assert out1.character.source == "detective_auto"
        assert out1.character.sample_sha256 == sha

        # Second investigation with contradiction must NOT pollute KB
        out2 = await detective.investigate(
            DetectiveRequest(sha256="b" * 64, raw_bytes=raw)
        )
        assert out2.status == "rejected"
        assert "hard_contradictions" in out2.reason
        assert await kb.get_character("bad_char") is None

        # Enqueue dedup & daily limit checks
        assert (
            detective.enqueue(DetectiveRequest(sha256="c" * 64, raw_bytes=raw)) is True
        )
        assert (
            detective.enqueue(DetectiveRequest(sha256="c" * 64, raw_bytes=raw)) is False
        )
        assert (
            detective.enqueue(DetectiveRequest(sha256="d" * 64, raw_bytes=raw)) is True
        )
        # Daily limit = 2 -> 3rd distinct sha rejected
        assert (
            detective.enqueue(DetectiveRequest(sha256="e" * 64, raw_bytes=raw)) is False
        )

        await detective.stop()
        await llm_client.aclose()
    finally:
        await ws_client.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_detective_protects_manual_card_string_false_and_quota() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        kb = CharacterKB(db)
        await kb.init()
        # Existing active manual card (with empty sample_sha256)
        await kb.upsert_character(
            char_id="sakuraba_ema",
            name="樱羽艾玛",
            work="魔法少女的魔女审判",
            core_wd_tags=["white_hair", "pink_eyes", "beret"],
            traits={"hair": "手工维护白发描述"},
            lore_and_memes="手工维护群梗",
            source="manual",
            status="active",
        )

        step_responses = [
            # Investigation 1: existing manual character -> must NOT overwrite
            json.dumps({"hair": "白发", "search_queries": ["樱羽艾玛"]}),
            json.dumps(
                {
                    "verified": True,
                    "reason": "三项特征吻合",
                    "matched_visual_evidence": ["白发", "粉瞳", "贝雷帽"],
                    "contradictions": [],
                    "character": {
                        "id": "sakuraba_ema",
                        "name": "樱羽艾玛",
                        "work": "错误作品名",
                        "core_wd_tags": ["white_hair"],
                        "traits": {"hair": "自动覆盖"},
                        "lore_and_memes": "自动覆盖",
                    },
                },
                ensure_ascii=False,
            ),
            # Investigation 2: string "false" for verified must NOT bypass gate!
            json.dumps({"hair": "绿发", "search_queries": ["绿发角色"]}),
            json.dumps(
                {
                    "verified": "false",
                    "reason": "无法确认",
                    "matched_visual_evidence": ["a", "b", "c"],
                    "contradictions": [],
                    "character": {"id": "ghost", "name": "幻觉角色"},
                },
                ensure_ascii=False,
            ),
        ]

        def _llm_handler(request: httpx.Request) -> httpx.Response:
            content = step_responses.pop(0)
            return httpx.Response(
                200,
                json={
                    "model": "detective-vlm",
                    "choices": [
                        {"message": {"content": content}, "finish_reason": "stop"}
                    ],
                },
            )

        llm_client = httpx.AsyncClient(transport=httpx.MockTransport(_llm_handler))
        wall_now = [1_700_000_000.0]
        vcfg = VisionConfig(
            enabled=True,
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            model="detective-vlm",
            detective_enabled=True,
            detective_auto_approve=False,
            detective_daily_limit=1,
        )
        transport = OpenAIChatTransport(
            profile=resolve_openai_compat(base_url=vcfg.base_url, model=vcfg.model),
            model=vcfg.model,
            api_key=vcfg.api_key,
            http_client=llm_client,
        )
        detective = CharacterDetective(
            vcfg,
            kb,
            transport=transport,
            wall_clock_fn=lambda: wall_now[0],
            max_queue_size=1,
        )
        raw = _sample_image_bytes()
        sha = hashlib.sha256(raw).hexdigest()

        # P1-2: existing manual active card preserved & sample_sha256 backfilled
        out_existing = await detective.investigate(
            DetectiveRequest(sha256=sha, raw_bytes=raw)
        )
        assert out_existing.status == "skipped"
        assert out_existing.reason == "already_exists:sakuraba_ema"
        kept = await kb.get_character("sakuraba_ema")
        assert kept is not None
        assert kept.status == "active"
        assert kept.source == "manual"
        assert kept.traits["hair"] == "手工维护白发描述"
        assert kept.lore_and_memes == "手工维护群梗"
        assert kept.sample_sha256 == sha

        # P1-5: "verified": "false" must be rejected
        out_str_false = await detective.investigate(
            DetectiveRequest(sha256="9" * 64, raw_bytes=raw)
        )
        assert out_str_false.status == "rejected"
        assert await kb.get_character("ghost") is None

        # P1-6: full queue & daily limit must NOT leak quota or blacklist sha256
        detective._queue.put_nowait(DetectiveRequest(sha256="0" * 64, raw_bytes=raw))
        # Queue is full -> rejected, quota still 0, sha "1"*64 NOT blacklisted
        assert (
            detective.enqueue(DetectiveRequest(sha256="1" * 64, raw_bytes=raw)) is False
        )
        assert detective._daily_count == 0
        assert ("1" * 64) not in detective._seen_sha256

        # Drain queue, now "1"*64 succeeds (consumes daily limit 1/1)
        detective._queue.get_nowait()
        assert (
            detective.enqueue(DetectiveRequest(sha256="1" * 64, raw_bytes=raw)) is True
        )
        # Cancel worker so queue/test stays deterministic
        if detective._worker_task is not None:
            detective._worker_task.cancel()
            detective._worker_task = None
        detective._queue.get_nowait()

        # Over daily limit -> "2"*64 rejected and NOT blacklisted
        assert (
            detective.enqueue(DetectiveRequest(sha256="2" * 64, raw_bytes=raw)) is False
        )
        assert ("2" * 64) not in detective._seen_sha256

        # Next day -> quota resets and "2"*64 is accepted!
        wall_now[0] += 86400.0
        assert (
            detective.enqueue(DetectiveRequest(sha256="2" * 64, raw_bytes=raw)) is True
        )

        await detective.stop()
        await llm_client.aclose()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_bot_close_order_captioner_detective_wd_web_search_db() -> None:
    from spectra.bot import SpectraBot
    from spectra.config import AppConfig, DatabaseConfig

    close_order: list[str] = []

    class _Recorder:
        def __init__(self, label: str) -> None:
            self._label = label

        async def close(self) -> None:
            close_order.append(self._label)

        async def stop(self) -> None:
            close_order.append(self._label)

        async def unload(self) -> None:
            close_order.append(self._label)

    cfg = AppConfig(db=DatabaseConfig(path=":memory:"))
    bot = SpectraBot(cfg)
    bot._captioner = _Recorder("captioner")  # type: ignore[assignment]
    bot._owns_captioner = True
    bot._character_detective = _Recorder("character_detective")  # type: ignore[assignment]
    bot._owns_character_detective = True
    bot._wd_tagger = _Recorder("wd_tagger")  # type: ignore[assignment]
    bot._owns_wd_tagger = True
    bot._web_search = _Recorder("web_search")  # type: ignore[assignment]
    bot._owns_web_search = True
    bot._db = _Recorder("db")  # type: ignore[assignment]
    bot._owns_db = True

    await bot.close()
    assert close_order == [
        "captioner",
        "character_detective",
        "wd_tagger",
        "web_search",
        "db",
    ]
