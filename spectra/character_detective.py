"""Async slow-path character detective for automated CharacterKB expansion.

Runs off the real-time chat path using a bounded queue, SHA-256 deduplication,
and daily rate limiting. Executes a 3-step pipeline:
1. Fine-grained visual appearance & OCR extraction (multimodal).
2. Web search via :meth:`spectra.web_search.WebSearchToolkit.search`.
3. Multimodal hard-falsification verification (>= 3 visual matches, 0 contradictions)
   before writing to :class:`spectra.character_kb.CharacterKB`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

import httpx

from spectra.character_kb import (
    _GENERIC_NON_IDENTITY_TAGS,
    _SLUG_NON_ALNUM_RE,
    CharacterKB,
    CharacterRecord,
    make_character_slug,
    normalize_wd_tag,
    parse_bool,
)
from spectra.config import VisionConfig
from spectra.model_transport import (
    OpenAIChatTransport,
    RetryPolicy,
    model_call_scope,
)
from spectra.providers import resolve_openai_compat
from spectra.usage import UsageCallback
from spectra.vision import prepare_image_sync
from spectra.web_search import WebSearchToolkit

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_MAX_QUEUE_SIZE = 32
_MAX_SEEN_SHA256 = 2048
_MAX_SEARCH_QUERIES = 3
_MAX_SEARCH_SNIPPET_CHARS = 1800

_STEP1_EXTRACT_PROMPT = (
    "你是动漫角色外貌分析与检索词生成专家。请仔细观察图片，并结合下方客观参考标签，"
    "提取该角色最核心、最具有区分度的视觉外观与图中文字，"
    "生成 1~3 条用于联网查证角色身份的精准检索词。\n"
    "严格仅输出一个合法 JSON 对象（不要输出 Markdown 代码块或任何额外解释）：\n"
    "{\n"
    '  "hair": "发色、发型、长度、呆毛/双马尾等",\n'
    '  "eyes": "瞳色、异色瞳、眼神/特殊瞳孔等",\n'
    '  "ears_or_horns": "兽耳、尖耳、角、光环等，无则留空",\n'
    '  "headwear": "帽子、贝雷帽、发饰、发花、发夹等，无则留空",\n'
    '  "outfit": "显著服装特征与配色",\n'
    '  "distinguishing": "泪痣、眼罩、疤痕、武器等辨识特征",\n'
    '  "ocr_text": "图中可见文字（人名/台词/水印等），无则留空",\n'
    '  "search_queries": ["检索词1", "检索词2"]\n'
    "}"
)

_STEP3_VERIFY_PROMPT = (
    "你是严谨的动漫角色考据与反证核验官。请将图片中的角色与下方联网检索摘要逐项交叉比对。\n"
    "【硬性核验准则】\n"
    "1. 必须有至少 3 条明确可见的视觉特征（发色发型、瞳色、头饰/兽耳/角、"
    "服装标志、显著配饰等）与候选角色完全吻合；\n"
    "2. 必须保证 0 条硬视觉矛盾（例如发色/瞳色明显不符、"
    "缺少角色标志性兽耳或角、服装风格完全不同等）；\n"
    "3. 若搜索结果不充分、存在同名/撞脸歧义或有任何硬视觉矛盾，"
    "必须将 verified 设为 false，绝不猜测凑数！\n"
    "严格仅输出一个合法 JSON 对象（不要输出 Markdown 代码块或任何额外解释）：\n"
    "{\n"
    '  "verified": true,\n'
    '  "reason": "简要核验结论",\n'
    '  "matched_visual_evidence": ["吻合证据1", "吻合证据2", "吻合证据3"],\n'
    '  "contradictions": [],\n'
    '  "character": {\n'
    '    "id": "lowercase_english_slug",\n'
    '    "name": "角色中文常用名",\n'
    '    "aliases": ["常用外号或日文/英文名"],\n'
    '    "work": "所属作品中文名",\n'
    '    "wd_tag": "Danbooru角色英文tag（不确定留空字符串）",\n'
    '    "core_wd_tags": ["white_hair", "pink_eyes", "beret"],\n'
    '    "traits": {\n'
    '      "hair": "...",\n'
    '      "eyes": "...",\n'
    '      "ears_or_horns": "...",\n'
    '      "headwear": "...",\n'
    '      "outfit": "...",\n'
    '      "distinguishing": "...",\n'
    '      "must_match": ["至少2条必须吻合的核心视觉特征"],\n'
    '      "anti_confusion": ["容易混淆的其他角色或排除条件"]\n'
    "    },\n"
    '    "lore_and_memes": "一句简短设定或常见群梗"\n'
    "  }\n"
    "}"
)


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


@dataclass(slots=True, frozen=True)
class DetectiveRequest:
    """Input payload for an asynchronous or on-demand character investigation."""

    sha256: str
    raw_bytes: bytes
    wd_general_tags: Mapping[str, float] = field(default_factory=dict)
    recent_works: tuple[str, ...] = ()
    ocr_text: str = ""
    hint: str = ""


@dataclass(slots=True, frozen=True)
class DetectiveOutcome:
    """Structured outcome of a single character detective investigation."""

    status: Literal["saved", "rejected", "skipped", "error"]
    reason: str = ""
    character: CharacterRecord | None = None
    extracted_features: dict[str, Any] | None = None
    search_queries: tuple[str, ...] = ()
    search_hits: int = 0
    verified_evidence: tuple[str, ...] = ()


class CharacterDetective:
    """Bounded async background detective that expands :class:`CharacterKB`."""

    def __init__(
        self,
        config: VisionConfig,
        character_kb: CharacterKB,
        *,
        web_search: WebSearchToolkit | None = None,
        transport: OpenAIChatTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
        usage_callback: UsageCallback | None = None,
        wall_clock_fn: Callable[[], float] = time.time,
        max_queue_size: int = _MAX_QUEUE_SIZE,
    ) -> None:
        self._config = config
        self._kb = character_kb
        self._web_search = web_search
        self._usage_callback = usage_callback
        self._wall_clock_fn = wall_clock_fn
        self._owns_transport = transport is None
        self._transport = transport or self._build_transport(http_client=http_client)

        self._queue: asyncio.Queue[DetectiveRequest] = asyncio.Queue(
            maxsize=max(1, int(max_queue_size))
        )
        self._seen_sha256: OrderedDict[str, None] = OrderedDict()
        self._daily_date: str = ""
        self._daily_count: int = 0
        self._worker_task: asyncio.Task[None] | None = None
        self._closed: bool = False

    def _effective_api_key(self) -> str:
        return self._config.detective_api_key.strip() or self._config.api_key.strip()

    def _effective_base_url(self) -> str:
        return self._config.detective_base_url.strip() or self._config.base_url.strip()

    def _effective_model(self) -> str:
        return self._config.detective_model.strip() or self._config.model.strip()

    def _effective_reasoning_effort(self) -> str:
        return (
            self._config.detective_reasoning_effort.strip()
            or self._config.reasoning_effort.strip()
        )

    def _build_transport(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> OpenAIChatTransport:
        model = self._effective_model()
        base_url = self._effective_base_url()
        api_key = self._effective_api_key()
        profile = resolve_openai_compat(
            base_url=base_url,
            model=model,
            custom_headers=self._config.custom_headers,
            extra_body=self._config.extra_body,
        )
        return OpenAIChatTransport(
            profile=profile,
            model=model,
            api_key=api_key,
            default_session="spectra:detective",
            http_client=http_client,
            default_timeout_sec=self._config.detective_timeout_sec,
        )

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        """Attach or replace the model usage telemetry callback."""
        self._usage_callback = callback

    def _today_key(self) -> str:
        ts = float(self._wall_clock_fn())
        return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")

    def _has_daily_quota(self) -> bool:
        limit = int(self._config.detective_daily_limit)
        if limit <= 0:
            return True
        today = self._today_key()
        if today != self._daily_date:
            self._daily_date = today
            self._daily_count = 0
        return self._daily_count < limit

    def _consume_daily_quota(self) -> None:
        limit = int(self._config.detective_daily_limit)
        if limit <= 0:
            return
        today = self._today_key()
        if today != self._daily_date:
            self._daily_date = today
            self._daily_count = 0
        self._daily_count += 1

    def _record_seen(self, digest: str) -> None:
        self._seen_sha256[digest] = None
        while len(self._seen_sha256) > _MAX_SEEN_SHA256:
            self._seen_sha256.popitem(last=False)

    def start(self) -> None:
        """Start the background detective consumer task if not already running."""
        if self._closed:
            return
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(
                self._worker_loop(),
                name="spectra-character-detective",
            )

    async def stop(self) -> None:
        """Stop the background worker task and close owned HTTP transport."""
        self._closed = True
        if self._worker_task is not None:
            task, self._worker_task = self._worker_task, None
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._owns_transport:
            await self._transport.aclose()

    close = stop

    def enqueue(self, request: DetectiveRequest) -> bool:
        """Non-blocking enqueue for background investigation.

        Checks queue capacity, deduplication, and daily quota BEFORE mutating
        internal state so rejected requests never leak quota or blacklist sha256.
        """
        if self._closed or not self._config.detective_enabled:
            return False
        if not self._effective_api_key() or not request.raw_bytes:
            return False
        digest = request.sha256.strip().lower()
        if not digest or digest in self._seen_sha256:
            return False
        if self._queue.full():
            logger.info(
                "CharacterDetective queue full (%d); dropping %s.",
                self._queue.maxsize,
                digest[:12],
            )
            return False
        if not self._has_daily_quota():
            logger.info(
                "CharacterDetective daily limit (%d) reached; skipping %s.",
                self._config.detective_daily_limit,
                digest[:12],
            )
            return False
        try:
            self._queue.put_nowait(request)
        except asyncio.QueueFull:
            logger.info(
                "CharacterDetective queue full (%d); dropping %s.",
                self._queue.maxsize,
                digest[:12],
            )
            return False
        self._record_seen(digest)
        self._consume_daily_quota()
        try:
            self.start()
        except RuntimeError:
            # No running event loop (e.g. synchronous unit test inspecting queue).
            pass
        return True

    async def _worker_loop(self) -> None:
        while not self._closed:
            try:
                req = await self._queue.get()
            except asyncio.CancelledError:
                break
            try:
                outcome = await self.investigate(req, force=True)
                logger.info(
                    "CharacterDetective finished %s: status=%s reason=%s",
                    req.sha256[:12],
                    outcome.status,
                    outcome.reason,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "CharacterDetective worker failed on %s",
                    req.sha256[:12],
                )
            finally:
                self._queue.task_done()

    async def _call_vlm_json(
        self,
        *,
        data_url: str,
        prompt: str,
        scene: str,
    ) -> dict[str, Any] | None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        resp = await self._transport.chat_completions(
            messages,
            temperature=0.0,
            response_format={"type": "json_object"},
            reasoning_effort=self._effective_reasoning_effort(),
            timeout_sec=self._config.detective_timeout_sec,
            retry_policy=RetryPolicy(max_retries=1),
            scene=scene,
            role_label="character_detective",
            session_key="spectra:detective",
            usage_kind="vision",
            usage_callback=self._usage_callback,
            strip_response_format_on_400=True,
        )
        if not resp.ok or not resp.output_text:
            return None
        return _parse_json_object(resp.output_text)

    async def investigate(
        self,
        request: DetectiveRequest,
        *,
        force: bool = False,
    ) -> DetectiveOutcome:
        """Run the full 3-step investigation synchronously and return the outcome."""
        if not request.raw_bytes:
            return DetectiveOutcome(status="skipped", reason="empty_image_bytes")
        if not self._effective_api_key():
            return DetectiveOutcome(status="skipped", reason="missing_api_key")
        if not force and not self._config.detective_enabled:
            return DetectiveOutcome(status="skipped", reason="detective_disabled")

        try:
            prepared_bytes, mime_type, _ = await asyncio.to_thread(
                prepare_image_sync,
                request.raw_bytes,
                min(self._config.max_size, 1024),
            )
            encoded = base64.b64encode(prepared_bytes).decode("ascii")
            data_url = f"data:{mime_type};base64,{encoded}"
        except Exception as exc:
            return DetectiveOutcome(
                status="error",
                reason=f"prepare_image_failed:{type(exc).__name__}",
            )

        wd_anchor_tags = [
            f"{normalize_wd_tag(k)}({v:.2f})"
            for k, v in sorted(
                request.wd_general_tags.items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
            if normalize_wd_tag(k) not in _GENERIC_NON_IDENTITY_TAGS
        ][:20]

        with model_call_scope(
            trace_id=f"detective:{uuid4().hex[:8]}",
            session_key="spectra:detective",
        ):
            # Step 1: Fine-grained appearance & OCR extraction
            step1_ctx_lines = [_STEP1_EXTRACT_PROMPT]
            if wd_anchor_tags:
                step1_ctx_lines.append(
                    f"\n参考 WD 客观视觉属性：{', '.join(wd_anchor_tags)}"
                )
            if request.ocr_text.strip():
                step1_ctx_lines.append(f"已知图中文字：{request.ocr_text.strip()}")
            if request.recent_works:
                step1_ctx_lines.append(
                    f"群聊近期提及作品/话题：{', '.join(request.recent_works)}"
                )
            if request.hint.strip():
                step1_ctx_lines.append(f"额外线索：{request.hint.strip()}")

            extracted = await self._call_vlm_json(
                data_url=data_url,
                prompt="\n".join(step1_ctx_lines),
                scene="detective_extract",
            )
            if extracted is None:
                return DetectiveOutcome(
                    status="error",
                    reason="step1_extract_failed",
                )

            raw_queries = extracted.get("search_queries")
            queries: list[str] = []
            if isinstance(raw_queries, Sequence) and not isinstance(
                raw_queries, str | bytes
            ):
                for q in raw_queries:
                    if isinstance(q, str) and q.strip():
                        cleaned_q = q.strip()
                        if cleaned_q not in queries:
                            queries.append(cleaned_q)
                        if len(queries) >= _MAX_SEARCH_QUERIES:
                            break

            # Step 2: Web search
            search_blocks: list[str] = []
            search_hits = 0
            if self._web_search is not None and queries:
                for q in queries:
                    try:
                        res_text = await self._web_search.search(q, max_results=5)
                    except Exception as exc:
                        logger.warning("Detective web search error: %s", exc)
                        res_text = ""
                    if res_text and res_text.strip():
                        search_hits += 1
                        snippet = res_text.strip()[:_MAX_SEARCH_SNIPPET_CHARS]
                        search_blocks.append(f"### Query: {q}\n{snippet}")

            # Step 3: Multimodal hard-falsification verification
            step3_lines = [
                _STEP3_VERIFY_PROMPT,
                "\n【Step 1 提取的外貌与文字】",
                json.dumps(extracted, ensure_ascii=False),
            ]
            if wd_anchor_tags:
                step3_lines.append(
                    f"\n【WD 客观视觉属性】\n{', '.join(wd_anchor_tags)}"
                )
            if search_blocks:
                step3_lines.append("\n【联网检索结果】\n" + "\n\n".join(search_blocks))
            else:
                step3_lines.append(
                    "\n【联网检索结果】\n"
                    "（无可用搜索结果；若无法确凿验证请返回 verified=false）"
                )

            verdict_obj = await self._call_vlm_json(
                data_url=data_url,
                prompt="\n".join(step3_lines),
                scene="detective_verify",
            )
            if verdict_obj is None:
                return DetectiveOutcome(
                    status="error",
                    reason="step3_verify_failed",
                    extracted_features=extracted,
                    search_queries=tuple(queries),
                    search_hits=search_hits,
                )

        # Deterministic code-side gate: never pollute KB on weak/contradicted evidence.
        verified_flag = parse_bool(verdict_obj.get("verified"), default=False)
        reason = str(verdict_obj.get("reason") or "").strip()
        raw_evidence = verdict_obj.get("matched_visual_evidence")
        evidence = tuple(
            str(item).strip()
            for item in (raw_evidence if isinstance(raw_evidence, list) else [])
            if isinstance(item, str) and item.strip()
        )
        raw_contradictions = verdict_obj.get("contradictions")
        contradictions = tuple(
            str(item).strip()
            for item in (
                raw_contradictions if isinstance(raw_contradictions, list) else []
            )
            if isinstance(item, str) and item.strip()
        )

        if not verified_flag:
            return DetectiveOutcome(
                status="rejected",
                reason=reason or "model_rejected",
                extracted_features=extracted,
                search_queries=tuple(queries),
                search_hits=search_hits,
                verified_evidence=evidence,
            )
        if contradictions:
            return DetectiveOutcome(
                status="rejected",
                reason=f"hard_contradictions:{len(contradictions)}",
                extracted_features=extracted,
                search_queries=tuple(queries),
                search_hits=search_hits,
                verified_evidence=evidence,
            )
        if len(evidence) < 3:
            return DetectiveOutcome(
                status="rejected",
                reason=f"insufficient_visual_evidence:{len(evidence)}",
                extracted_features=extracted,
                search_queries=tuple(queries),
                search_hits=search_hits,
                verified_evidence=evidence,
            )

        char_payload = verdict_obj.get("character")
        if not isinstance(char_payload, Mapping):
            return DetectiveOutcome(
                status="rejected",
                reason="missing_character_payload",
                extracted_features=extracted,
                search_queries=tuple(queries),
                search_hits=search_hits,
                verified_evidence=evidence,
            )
        char_name = str(char_payload.get("name") or "").strip()
        if not char_name:
            return DetectiveOutcome(
                status="rejected",
                reason="empty_character_name",
                extracted_features=extracted,
                search_queries=tuple(queries),
                search_hits=search_hits,
                verified_evidence=evidence,
            )

        raw_core_tags = char_payload.get("core_wd_tags")
        core_tags: list[str] = []
        if isinstance(raw_core_tags, Sequence) and not isinstance(
            raw_core_tags, str | bytes
        ):
            for t in raw_core_tags:
                nt = normalize_wd_tag(str(t))
                if nt and nt not in _GENERIC_NON_IDENTITY_TAGS and nt not in core_tags:
                    core_tags.append(nt)
        if not core_tags and request.wd_general_tags:
            for k, _ in sorted(
                request.wd_general_tags.items(),
                key=lambda kv: kv[1],
                reverse=True,
            ):
                nt = normalize_wd_tag(k)
                if nt and nt not in _GENERIC_NON_IDENTITY_TAGS and nt not in core_tags:
                    core_tags.append(nt)
                if len(core_tags) >= 8:
                    break

        raw_aliases = char_payload.get("aliases")
        aliases = (
            [str(a).strip() for a in raw_aliases if isinstance(a, str) and a.strip()]
            if isinstance(raw_aliases, Sequence)
            and not isinstance(raw_aliases, str | bytes)
            else []
        )
        raw_traits = char_payload.get("traits")
        traits = dict(raw_traits) if isinstance(raw_traits, Mapping) else {}
        if not traits.get("must_match") and evidence:
            traits["must_match"] = list(evidence[:4])

        raw_char_id = str(char_payload.get("id") or "").strip()
        char_work = str(char_payload.get("work") or "").strip()
        char_wd_tag = normalize_wd_tag(str(char_payload.get("wd_tag") or ""))
        if raw_char_id:
            candidate_slug = _SLUG_NON_ALNUM_RE.sub("_", raw_char_id.lower()).strip(
                "_"
            ) or make_character_slug(char_name, work=char_work, wd_tag=char_wd_tag)
        else:
            candidate_slug = make_character_slug(
                char_name, work=char_work, wd_tag=char_wd_tag
            )

        # Protect existing active or manual/seed cards from overwrite/downgrade.
        existing = await self._kb.get_character(candidate_slug)
        if existing is None and char_wd_tag:
            existing = await self._kb.find_by_wd_tag(char_wd_tag, active_only=False)
        if existing is None:
            existing = await self._kb.find_by_name_or_alias(
                char_name, active_only=False
            )
        if existing is not None and (
            existing.status == "active" or existing.source in ("manual", "seed")
        ):
            if not existing.sample_sha256 and request.sha256:
                await self._kb.fill_sample_sha256_if_empty(existing.id, request.sha256)
                refreshed = await self._kb.get_character(existing.id)
                if refreshed is not None:
                    existing = refreshed
            return DetectiveOutcome(
                status="skipped",
                reason=f"already_exists:{existing.id}",
                character=existing,
                extracted_features=extracted,
                search_queries=tuple(queries),
                search_hits=search_hits,
                verified_evidence=evidence,
            )

        target_status = (
            "active" if self._config.detective_auto_approve else "pending_review"
        )
        saved = await self._kb.upsert_character(
            char_id=candidate_slug,
            name=char_name,
            aliases=aliases,
            work=char_work,
            wd_tag=char_wd_tag,
            core_wd_tags=core_tags,
            traits=traits,
            lore_and_memes=str(char_payload.get("lore_and_memes") or "").strip(),
            source="detective_auto",
            sample_sha256=request.sha256,
            status=target_status,
        )
        return DetectiveOutcome(
            status="saved",
            reason=reason or f"verified_and_saved:{target_status}",
            character=saved,
            extracted_features=extracted,
            search_queries=tuple(queries),
            search_hits=search_hits,
            verified_evidence=evidence,
        )
