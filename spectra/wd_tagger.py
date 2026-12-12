"""Local WD-Tagger ONNX inference engine with lazy loading and idle unloading.

Implements Step 1 of the character recognition pipeline without PyTorch:
median-frame extraction for animated GIF/WebP, white-canvas RGB compositing,
square white padding, BICUBIC 448x448 resize, BGR float32 [0, 255] tensor,
and graceful degradation when optional ``onnxruntime`` / ``numpy`` dependencies
are not installed.
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from spectra.config import VisionConfig

logger = logging.getLogger(__name__)

WD_DEFAULT_IMAGE_SIZE = 448
_CHARACTER_PRESENCE_TAGS: tuple[str, ...] = (
    "1girl",
    "1boy",
    "multiple_girls",
    "multiple_boys",
    "2girls",
    "2boys",
    "3girls",
    "3boys",
    "4girls",
    "5girls",
    "6+girls",
)


@dataclass(slots=True)
class WdTagResult:
    """Output of a single local WD-Tagger ONNX inference pass."""

    is_anime_character: bool
    top_character: str | None
    top_character_prob: float
    top_characters: list[tuple[str, float]] = field(default_factory=list)
    general_tags: dict[str, float] = field(default_factory=dict)
    infer_ms: float = 0.0


def preprocess_image_for_wd_pil(
    raw_bytes: bytes,
    *,
    target_size: int = WD_DEFAULT_IMAGE_SIZE,
) -> Image.Image:
    """Decode raw image bytes into a white-padded square RGB PIL image.

    Follows the verified WD-Tagger preprocessing contract:
    1. Animated GIF/WebP selects the single median frame ``n_frames // 2``.
    2. Alpha/palette images are composited onto pure white ``(255, 255, 255)``.
    3. Non-square images are centered on a square white canvas.
    4. Resized with ``Image.Resampling.BICUBIC`` to ``(target_size, target_size)``.
    """
    if target_size < 1:
        raise ValueError(f"target_size must be >= 1, got {target_size}.")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        n_frames = int(getattr(img, "n_frames", 1))
        if n_frames > 1:
            img.seek(n_frames // 2)
        else:
            img.seek(0)
        oriented = ImageOps.exif_transpose(img)
        try:
            has_alpha = (
                "A" in oriented.getbands()
                or oriented.mode == "P"
                or "transparency" in oriented.info
            )
            if has_alpha:
                rgba = oriented.convert("RGBA")
                try:
                    rgb = Image.new("RGB", rgba.size, (255, 255, 255))
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
                finally:
                    rgba.close()
            else:
                rgb = oriented.convert("RGB")
        finally:
            if oriented is not img:
                oriented.close()

    try:
        w, h = rgb.size
        side = max(w, h)
        if w != h:
            square = Image.new("RGB", (side, side), (255, 255, 255))
            square.paste(rgb, ((side - w) // 2, (side - h) // 2))
            rgb.close()
            rgb = square

        if rgb.size != (target_size, target_size):
            resized = rgb.resize((target_size, target_size), Image.Resampling.BICUBIC)
            rgb.close()
            return resized
        return rgb
    except BaseException:
        rgb.close()
        raise


def preprocess_image_for_wd_array(
    raw_bytes: bytes,
    *,
    target_size: int = WD_DEFAULT_IMAGE_SIZE,
) -> Any:
    """Convert raw bytes to a ``(1, H, W, 3)`` BGR ``float32`` ``[0, 255]`` ndarray."""
    import numpy as np

    pil_img = preprocess_image_for_wd_pil(raw_bytes, target_size=target_size)
    try:
        rgb_arr = np.asarray(pil_img, dtype=np.float32)
    finally:
        pil_img.close()
    # RGB -> BGR, keep [0.0, 255.0] range (do NOT divide by 255).
    bgr_arr = rgb_arr[:, :, ::-1].copy()
    return np.expand_dims(bgr_arr, axis=0)


def load_selected_tags_csv(csv_path: Path) -> list[tuple[str, int]]:
    """Load ``(tag_name, category)`` rows from WD-Tagger ``selected_tags.csv``."""
    tags: list[tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = str(row.get("name") or "").strip()
            cat_raw = row.get("category")
            try:
                cat = int(cat_raw) if cat_raw is not None else 0
            except (TypeError, ValueError):
                cat = 0
            tags.append((name, cat))
    return tags


def parse_wd_probabilities(
    probs: Any,
    tags: list[tuple[str, int]],
    *,
    general_threshold: float = 0.35,
    top_k_characters: int = 5,
    infer_ms: float = 0.0,
) -> WdTagResult:
    """Parse raw model output probabilities and tags into :class:`WdTagResult`."""
    flat = [float(p) for p in probs]
    count = min(len(flat), len(tags))

    raw_general: dict[str, float] = {}
    general_filtered: list[tuple[str, float]] = []
    char_scores: list[tuple[str, float]] = []

    for idx in range(count):
        name, category = tags[idx]
        prob = flat[idx]
        if category == 0:
            raw_general[name] = prob
            if prob >= general_threshold:
                general_filtered.append((name, prob))
        elif category == 4:
            char_scores.append((name, prob))

    general_filtered.sort(key=lambda item: item[1], reverse=True)
    char_scores.sort(key=lambda item: item[1], reverse=True)

    no_humans_prob = raw_general.get("no_humans", 0.0)
    fake_screenshot_prob = raw_general.get("fake_screenshot", 0.0)
    max_person_prob = max(
        (raw_general.get(tag, 0.0) for tag in _CHARACTER_PRESENCE_TAGS),
        default=0.0,
    )
    is_anime_character = (
        no_humans_prob < 0.50
        and fake_screenshot_prob < 0.70
        and max_person_prob >= 0.35
    )

    top_chars = char_scores[: max(1, int(top_k_characters))]
    top_char_name = top_chars[0][0] if top_chars else None
    top_char_prob = top_chars[0][1] if top_chars else 0.0

    return WdTagResult(
        is_anime_character=is_anime_character,
        top_character=top_char_name,
        top_character_prob=top_char_prob,
        top_characters=top_chars,
        general_tags=dict(general_filtered),
        infer_ms=infer_ms,
    )


class WdTaggerEngine:
    """Lazy-loading, idle-unloading local WD-Tagger ONNX inference engine."""

    def __init__(
        self,
        config: VisionConfig,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        session_factory: Callable[[Path], Any] | None = None,
        load_failure_backoff_sec: float = 60.0,
    ) -> None:
        self._config = config
        self._clock_fn = clock_fn
        self._session_factory = session_factory
        self._load_failure_backoff_sec = max(0.0, float(load_failure_backoff_sec))
        self._lock = asyncio.Lock()
        self._session: Any | None = None
        self._input_name: str = ""
        self._target_size: int = WD_DEFAULT_IMAGE_SIZE
        self._tags: list[tuple[str, int]] = []
        self._last_used_at: float | None = None
        self._load_failed_logged: bool = False
        self._permanent_load_failure: bool = False
        self._next_load_retry_at: float | None = None
        self._idle_task: asyncio.Task[None] | None = None

    @property
    def is_loaded(self) -> bool:
        """Return whether the ONNX session is currently resident in memory."""
        return self._session is not None

    def _cancel_idle_timer(self) -> asyncio.Task[None] | None:
        task = self._idle_task
        self._idle_task = None
        if task is None:
            return None
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        if task is current:
            return None
        if not task.done():
            task.cancel()
        return task

    def _schedule_idle_unload(self) -> None:
        idle_sec = float(self._config.wd_idle_unload_sec)
        self._cancel_idle_timer()
        if idle_sec <= 0.0 or self._session is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _idle_waiter() -> None:
            try:
                await asyncio.sleep(idle_sec)
                await self.maybe_unload_idle()
            except asyncio.CancelledError:
                return

        self._idle_task = loop.create_task(
            _idle_waiter(), name="spectra-wd-idle-unload"
        )

    def _resolve_model_files_sync(self) -> tuple[Path, Path]:
        model_dir = self._config.wd_model_dir.strip()
        if model_dir:
            base = Path(model_dir).expanduser()
            model_path = base / "model.onnx"
            tags_path = base / "selected_tags.csv"
            if not model_path.is_file():
                raise FileNotFoundError(f"WD model.onnx not found: {model_path}")
            if not tags_path.is_file():
                raise FileNotFoundError(f"WD selected_tags.csv not found: {tags_path}")
            return model_path, tags_path

        repo_id = (
            self._config.wd_model_repo.strip() or "SmilingWolf/wd-swinv2-tagger-v3"
        )
        from huggingface_hub import hf_hub_download

        model_path = Path(hf_hub_download(repo_id=repo_id, filename="model.onnx"))
        tags_path = Path(hf_hub_download(repo_id=repo_id, filename="selected_tags.csv"))
        return model_path, tags_path

    def _load_sync(self) -> tuple[Any, str, int, list[tuple[str, int]]]:
        model_path, tags_path = self._resolve_model_files_sync()
        tags = load_selected_tags_csv(tags_path)
        if not tags:
            raise ValueError(f"No tags found in {tags_path}")

        if self._session_factory is not None:
            session = self._session_factory(model_path)
        else:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.inter_op_num_threads = 1
            sess_opts.intra_op_num_threads = 2
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

        inputs = session.get_inputs()
        input_name = str(inputs[0].name) if inputs else "input_1"
        target_size = WD_DEFAULT_IMAGE_SIZE
        if inputs:
            shape = getattr(inputs[0], "shape", None)
            if isinstance(shape, list | tuple) and len(shape) >= 3:
                dim = shape[1]
                if isinstance(dim, int) and dim > 0:
                    target_size = dim
        return session, input_name, target_size, tags

    async def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if self._permanent_load_failure:
            return False
        if (
            self._next_load_retry_at is not None
            and float(self._clock_fn()) < self._next_load_retry_at
        ):
            return False
        async with self._lock:
            if self._session is not None:
                return True
            if self._permanent_load_failure:
                return False
            now = float(self._clock_fn())
            if self._next_load_retry_at is not None and now < self._next_load_retry_at:
                return False
            try:
                session, input_name, target_size, tags = await asyncio.to_thread(
                    self._load_sync
                )
            except ImportError as exc:
                self._permanent_load_failure = True
                if not self._load_failed_logged:
                    logger.warning(
                        "WD-Tagger optional dependency missing (%s): %s; "
                        "disabling WD-Tagger for this process.",
                        type(exc).__name__,
                        exc,
                    )
                    self._load_failed_logged = True
                return False
            except Exception as exc:
                self._next_load_retry_at = (
                    float(self._clock_fn()) + self._load_failure_backoff_sec
                )
                if not self._load_failed_logged:
                    logger.warning(
                        "WD-Tagger unavailable (%s): %s; "
                        "backing off %.0fs and falling back to VLM-only vision.",
                        type(exc).__name__,
                        exc,
                        self._load_failure_backoff_sec,
                    )
                    self._load_failed_logged = True
                return False
            self._session = session
            self._input_name = input_name
            self._target_size = target_size
            self._tags = tags
            self._last_used_at = float(self._clock_fn())
            self._load_failed_logged = False
            self._next_load_retry_at = None
            self._schedule_idle_unload()
            logger.info(
                "Loaded WD-Tagger ONNX model (%d tags, input=%s, size=%d).",
                len(tags),
                input_name,
                target_size,
            )
            return True

    def _infer_sync(
        self,
        session: Any,
        input_name: str,
        target_size: int,
        tags: list[tuple[str, int]],
        raw_bytes: bytes,
    ) -> WdTagResult:
        started = time.perf_counter()
        tensor = preprocess_image_for_wd_array(raw_bytes, target_size=target_size)
        outputs = session.run(None, {input_name: tensor})
        probs = outputs[0][0]
        infer_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        return parse_wd_probabilities(
            probs,
            tags,
            general_threshold=self._config.wd_general_threshold,
            infer_ms=infer_ms,
        )

    async def predict(self, raw_bytes: bytes) -> WdTagResult | None:
        """Run local WD-Tagger inference on raw image bytes.

        Returns ``None`` if disabled, empty bytes, missing optional dependencies,
        or inference failure (graceful degradation).
        """
        if not self._config.wd_tagger_enabled or not raw_bytes:
            return None
        if not await self._ensure_loaded():
            return None

        async with self._lock:
            session = self._session
            input_name = self._input_name
            target_size = self._target_size
            tags = self._tags
            if session is None:
                return None
            try:
                result = await asyncio.to_thread(
                    self._infer_sync,
                    session,
                    input_name,
                    target_size,
                    tags,
                    raw_bytes,
                )
            except Exception as exc:
                logger.warning(
                    "WD-Tagger inference failed (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                return None
            self._last_used_at = float(self._clock_fn())
            self._schedule_idle_unload()
            return result

    async def maybe_unload_idle(self) -> bool:
        """Unload the ONNX session if idle longer than ``wd_idle_unload_sec``."""
        idle_sec = float(self._config.wd_idle_unload_sec)
        if idle_sec <= 0.0 or self._session is None or self._last_used_at is None:
            return False
        now = float(self._clock_fn())
        if (now - self._last_used_at) < idle_sec:
            return False
        cancelled: asyncio.Task[None] | None = None
        async with self._lock:
            if self._session is None or self._last_used_at is None:
                return False
            if (float(self._clock_fn()) - self._last_used_at) < idle_sec:
                return False
            self._session = None
            self._tags = []
            self._last_used_at = None
            cancelled = self._cancel_idle_timer()
            logger.info("Unloaded idle WD-Tagger ONNX session.")
        if cancelled is not None:
            await asyncio.gather(cancelled, return_exceptions=True)
        return True

    async def unload(self) -> None:
        """Explicitly release the ONNX session, tag table, and idle timer."""
        cancelled: asyncio.Task[None] | None = None
        async with self._lock:
            self._session = None
            self._tags = []
            self._last_used_at = None
            cancelled = self._cancel_idle_timer()
        if cancelled is not None:
            await asyncio.gather(cancelled, return_exceptions=True)
