"""Unit tests for spectra.wd_tagger (preprocessing, gating, lazy load, idle unload)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from spectra.config import VisionConfig
from spectra.wd_tagger import (
    WdTaggerEngine,
    load_selected_tags_csv,
    parse_wd_probabilities,
    preprocess_image_for_wd_pil,
)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_preprocess_gif_takes_median_frame() -> None:
    # 3-frame GIF: frame 0 = red, frame 1 (median 3//2=1) = green, frame 2 = blue.
    f0 = Image.new("RGB", (64, 64), (255, 0, 0))
    f1 = Image.new("RGB", (64, 64), (0, 220, 0))
    f2 = Image.new("RGB", (64, 64), (0, 0, 255))
    buf = io.BytesIO()
    f0.save(
        buf, format="GIF", save_all=True, append_images=[f1, f2], duration=50, loop=0
    )

    out = preprocess_image_for_wd_pil(buf.getvalue(), target_size=64)
    try:
        assert out.size == (64, 64)
        assert out.mode == "RGB"
        r, g, b = out.getpixel((32, 32))
        assert g > 180 and r < 40 and b < 40
    finally:
        out.close()


def test_preprocess_rgba_white_composite_and_square_pad() -> None:
    # Wide 80x40 RGBA image with transparent left half and blue right half.
    img = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
    for x in range(40, 80):
        for y in range(40):
            img.putpixel((x, y), (0, 0, 255, 255))
    raw = _png_bytes(img)

    out = preprocess_image_for_wd_pil(raw, target_size=80)
    try:
        assert out.size == (80, 80)
        assert out.mode == "RGB"
        # Top padding bar must be pure white
        assert out.getpixel((40, 5)) == (255, 255, 255)
        # Transparent left half composited onto white
        assert out.getpixel((10, 40)) == (255, 255, 255)
        # Opaque blue right half preserved
        r, g, b = out.getpixel((60, 40))
        assert b > 200 and r < 30 and g < 30
    finally:
        out.close()


def test_parse_wd_probabilities_gating_and_sorting() -> None:
    tags = [
        ("1girl", 0),
        ("white_hair", 0),
        ("pink_eyes", 0),
        ("no_humans", 0),
        ("fake_screenshot", 0),
        ("shiki_eiki", 4),
        ("hakurei_reimu", 4),
    ]

    # Valid anime character
    res = parse_wd_probabilities(
        [0.92, 0.85, 0.30, 0.02, 0.10, 0.91, 0.12],
        tags,
        general_threshold=0.35,
    )
    assert res.is_anime_character is True
    assert res.top_character == "shiki_eiki"
    assert res.top_character_prob == pytest.approx(0.91)
    assert list(res.general_tags.keys()) == ["1girl", "white_hair"]

    # Blocked by no_humans >= 0.50
    res_no_humans = parse_wd_probabilities(
        [0.80, 0.70, 0.60, 0.55, 0.10, 0.20, 0.10],
        tags,
    )
    assert res_no_humans.is_anime_character is False

    # Blocked by fake_screenshot >= 0.70
    res_ss = parse_wd_probabilities(
        [0.80, 0.70, 0.60, 0.05, 0.75, 0.20, 0.10],
        tags,
    )
    assert res_ss.is_anime_character is False

    # Blocked by low person prob < 0.35
    res_low = parse_wd_probabilities(
        [0.20, 0.70, 0.60, 0.05, 0.10, 0.20, 0.10],
        tags,
    )
    assert res_low.is_anime_character is False


def test_load_selected_tags_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "selected_tags.csv"
    csv_path.write_text(
        "tag_id,name,category,count\n1,1girl,0,100000\n2,shiki_eiki,4,5000\n",
        encoding="utf-8",
    )
    loaded = load_selected_tags_csv(csv_path)
    assert loaded == [("1girl", 0), ("shiki_eiki", 4)]


@pytest.mark.asyncio
async def test_wd_tagger_graceful_degradation_and_idle_unload(tmp_path: Path) -> None:
    raw = _png_bytes(Image.new("RGB", (32, 32), (100, 120, 140)))

    # 1. Disabled returns None
    eng_disabled = WdTaggerEngine(VisionConfig(wd_tagger_enabled=False))
    assert await eng_disabled.predict(raw) is None

    # 2. Missing local model dir degrades gracefully to None
    eng_missing = WdTaggerEngine(
        VisionConfig(wd_tagger_enabled=True, wd_model_dir=str(tmp_path / "nonexistent"))
    )
    assert await eng_missing.predict(raw) is None
    assert eng_missing.is_loaded is False

    # 3. Idle unload lifecycle with fake session
    (tmp_path / "model.onnx").write_bytes(b"fake-onnx")
    (tmp_path / "selected_tags.csv").write_text(
        "tag_id,name,category,count\n1,1girl,0,100\n2,white_hair,0,50\n",
        encoding="utf-8",
    )
    now = [100.0]

    class _FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_1", shape=[1, 64, 64, 3])]

        def run(self, _out, _feed):
            return [[[0.95, 0.80]]]

    eng = WdTaggerEngine(
        VisionConfig(
            wd_tagger_enabled=True,
            wd_model_dir=str(tmp_path),
            wd_idle_unload_sec=60.0,
        ),
        clock_fn=lambda: now[0],
        session_factory=lambda _p: _FakeSession(),
    )
    loaded_ok = await eng._ensure_loaded()
    assert loaded_ok is True
    assert eng.is_loaded is True

    # Not idle yet
    now[0] = 130.0
    assert await eng.maybe_unload_idle() is False
    assert eng.is_loaded is True

    # Past idle_unload_sec -> unloaded
    now[0] = 161.0
    assert await eng.maybe_unload_idle() is True
    assert eng.is_loaded is False


@pytest.mark.asyncio
async def test_wd_tagger_auto_idle_timer_and_load_failure_backoff(
    tmp_path: Path,
) -> None:
    import asyncio

    (tmp_path / "model.onnx").write_bytes(b"fake-onnx")
    (tmp_path / "selected_tags.csv").write_text(
        "tag_id,name,category,count\n1,1girl,0,100\n",
        encoding="utf-8",
    )

    class _FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_1", shape=[1, 64, 64, 3])]

        def run(self, _out, _feed):
            return [[[0.95]]]

    # 1. Auto idle timer unloads without manual maybe_unload_idle() calls.
    eng_auto = WdTaggerEngine(
        VisionConfig(
            wd_tagger_enabled=True,
            wd_model_dir=str(tmp_path),
            wd_idle_unload_sec=0.05,
        ),
        session_factory=lambda _p: _FakeSession(),
    )
    assert await eng_auto._ensure_loaded() is True
    assert eng_auto.is_loaded is True
    await asyncio.sleep(0.12)
    assert eng_auto.is_loaded is False
    await eng_auto.unload()

    # 2. Transient load failure backs off for load_failure_backoff_sec.
    now = [1000.0]
    attempts = [0]

    def _flaky_factory(_p: Path) -> Any:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("transient io error")
        return _FakeSession()

    eng_backoff = WdTaggerEngine(
        VisionConfig(
            wd_tagger_enabled=True,
            wd_model_dir=str(tmp_path),
            wd_idle_unload_sec=0.0,
        ),
        clock_fn=lambda: now[0],
        session_factory=_flaky_factory,
        load_failure_backoff_sec=60.0,
    )
    assert await eng_backoff._ensure_loaded() is False
    assert attempts[0] == 1
    # Within backoff window -> short-circuited, no retry
    now[0] = 1030.0
    assert await eng_backoff._ensure_loaded() is False
    assert attempts[0] == 1
    # Past backoff window -> retries and succeeds
    now[0] = 1061.0
    assert await eng_backoff._ensure_loaded() is True
    assert attempts[0] == 2
    await eng_backoff.unload()

    # 3. ImportError permanently short-circuits for the process lifetime.
    import_attempts = [0]

    def _missing_dep(_p: Path) -> Any:
        import_attempts[0] += 1
        raise ImportError("onnxruntime missing")

    eng_imp = WdTaggerEngine(
        VisionConfig(
            wd_tagger_enabled=True,
            wd_model_dir=str(tmp_path),
            wd_idle_unload_sec=0.0,
        ),
        clock_fn=lambda: now[0],
        session_factory=_missing_dep,
        load_failure_backoff_sec=1.0,
    )
    assert await eng_imp._ensure_loaded() is False
    now[0] = 9999.0
    assert await eng_imp._ensure_loaded() is False
    assert import_attempts[0] == 1
