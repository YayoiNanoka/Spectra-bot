"""PR #141 regression tests: Director system/criteria prompt deduplication."""

from __future__ import annotations

import re
from pathlib import Path

from spectra.config import (
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    AppConfig,
    save_config,
)
from spectra.director import _SCHEMA_BLOCK, build_director_system_prompt

# Pre-PR #141 baseline of build_director_system_prompt() with default config.
_PRE_PR141_FULL_PROMPT_CHARS = 5853


def test_director_prompt_materially_slimmer_than_pre_pr141_baseline() -> None:
    """Combined Director system prompt trims >= 1,100 chars and stays <= 4,800 chars."""
    full_prompt = build_director_system_prompt()
    assert len(full_prompt) <= 4800, (
        f"Expected build_director_system_prompt() <= 4800 chars, got {len(full_prompt)}"
    )
    saved = _PRE_PR141_FULL_PROMPT_CHARS - len(full_prompt)
    assert saved >= 1100, (
        f"Expected >= 1100 chars saved vs baseline ({_PRE_PR141_FULL_PROMPT_CHARS}), "
        f"got {saved} (current={len(full_prompt)})"
    )


def test_ten_cases_4d_value_gate_veto_and_honesty_boundary_intact() -> None:
    """All 10 Cases, 4D value gate, empty-talk/repost veto, and honesty boundary."""
    criteria = DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    # All 10 positive/negative reference cases preserved.
    expected_case_markers = (
        "❌ 1.",
        "❌ 2.",
        "❌ 3.",
        "❌ 4.",
        "❌ 5.",
        "✅ 6.",
        "✅ 7.",
        "✅ 8.",
        "✅ 9.",
        "❌ 10.",
    )
    for marker in expected_case_markers:
        assert marker in criteria, f"Missing reference case marker: {marker}"

    # 4D Value Gate preserved.
    for dim in (
        "有帮助（help）",
        "有趣（humor）",
        "随口接一句（react）",
        "有温度（care）",
    ):
        assert dim in criteria, f"Missing 4D value gate dimension: {dim}"

    # Stage-1 coarse filter & hard exclusions preserved (PR #145).
    assert "硬排除四类情况" in criteria
    assert "交给发言者自行判断是否开口" in criteria
    assert "无需提前想好回复、笑点或新角度" in criteria
    assert "just_sent_self_replies" in criteria

    # Video & unfetched link honesty boundary preserved in system prompt.
    sys_prompt = DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "你看不到视频画面与音频内容" in sys_prompt
    assert "也打不开未抓取的外部网页链接" in sys_prompt
    assert "严禁安排回复假装看过或瞎编具体内容" in sys_prompt


def test_deduplicated_sections_not_repeated_in_schema_block() -> None:
    """just_sent_self_replies and reply_brief prose live once in system prompt."""
    assert "just_sent_self_replies" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "just_sent_self_replies" not in _SCHEMA_BLOCK
    assert "reply_brief.focus" not in _SCHEMA_BLOCK


def test_schema_block_pr138_sparse_contract_and_wait_preserved() -> None:
    """_SCHEMA_BLOCK keeps PR #138 sparse rules, reason<action, and wait."""
    assert "布尔字段缺省即 `false`" in _SCHEMA_BLOCK
    assert "`reply_to`" in _SCHEMA_BLOCK
    assert '"message_updates":[]' in _SCHEMA_BLOCK
    assert "summary_update" in _SCHEMA_BLOCK
    assert '"focus"' not in _SCHEMA_BLOCK
    assert (
        '"reply_brief":{"intent":"help|humor|care|react","avoid":""}' in _SCHEMA_BLOCK
    )
    assert "wait" in _SCHEMA_BLOCK
    assert "`wait`" in DEFAULT_DIRECTOR_SYSTEM_PROMPT

    action_lines = [ln for ln in _SCHEMA_BLOCK.splitlines() if '"action"' in ln]
    assert len(action_lines) == 2
    for ln in action_lines:
        assert ln.index('"reason"') < ln.index('"action"')


def test_prompt_hygiene_placeholders_and_example_config_sync(tmp_path: Path) -> None:
    """Zero standalone 'bot' leak, placeholders intact, config.example.json synced."""
    for blob in (
        DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
        _SCHEMA_BLOCK,
    ):
        assert re.search(r"\bbot\b", blob, flags=re.IGNORECASE) is None
        assert "鲸团" not in blob
        assert "妈妈雷达" not in blob

    assert "{bot_name}" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "{bot_name}" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "{topic_promote_min_messages}" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "关怀雷达" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert example_path.read_bytes() == regenerated.read_bytes()
