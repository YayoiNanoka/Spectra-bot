"""Assistant output sanitizer for leaked markup, tool tags, and echoed prefixes."""

from __future__ import annotations

import re

_SYSTEM_REMINDER_BLOCK_RE = re.compile(
    r"<system_reminder>.*?</system_reminder>",
    re.IGNORECASE | re.DOTALL,
)
_SYSTEM_REMINDER_UNCLOSED_RE = re.compile(
    r"<system_reminder>[^\n]*",
    re.IGNORECASE,
)
_SYSTEM_REMINDER_STRAY_CLOSE_RE = re.compile(
    r"</system_reminder>",
    re.IGNORECASE,
)
_DSML_FUNCTION_CALLS_RE = re.compile(
    r"<\s*[|｜]+\s*DSML\s*[|｜]+\s*function_calls\s*>.*?"
    r"(?:<\s*/\s*[|｜]+\s*DSML\s*[|｜]+\s*function_calls\s*>|$)",
    re.IGNORECASE | re.DOTALL,
)
_DSML_TAG_RE = re.compile(
    r"<\s*/?\s*[|｜]+\s*DSML\s*[|｜]+[^>]*>",
    re.IGNORECASE,
)
_FULLWIDTH_TOOL_CALLS_BLOCK_RE = re.compile(
    r"<｜tool▁calls▁begin｜>.*?(?:<｜tool▁calls▁end｜>|$)",
    re.DOTALL,
)
_FULLWIDTH_TOOL_TOKEN_RE = re.compile(r"<｜[^｜>\n]*▁[^｜>\n]*｜>")
_XML_TOOL_CALL_BLOCK_RE = re.compile(
    r"<\s*tool_call\s*>.*?(?:<\s*/\s*tool_call\s*>|$)",
    re.IGNORECASE | re.DOTALL,
)
_USER_META_LEAK_RE = re.compile(r"User ID:\s*\d+\s*,\s*Nickname:[^\n<]*")
_ECHOED_GROUP_PREFIX_RE = re.compile(
    r"^[ \t]*\[[^\]\n]{1,64}\(\d{5,15}\)\s+\d{1,2}:\d{2}\]:[ \t]*",
    re.MULTILINE,
)
_ECHOED_BOT_PREFIX_RE = re.compile(
    r"^[ \t]*\[Spectra\]:[ \t]*",
    re.MULTILINE,
)

_DIRTY_PATTERNS: tuple[re.Pattern[str], ...] = (
    _SYSTEM_REMINDER_BLOCK_RE,
    _SYSTEM_REMINDER_UNCLOSED_RE,
    _SYSTEM_REMINDER_STRAY_CLOSE_RE,
    _DSML_FUNCTION_CALLS_RE,
    _DSML_TAG_RE,
    _FULLWIDTH_TOOL_CALLS_BLOCK_RE,
    _FULLWIDTH_TOOL_TOKEN_RE,
    _XML_TOOL_CALL_BLOCK_RE,
    _USER_META_LEAK_RE,
    _ECHOED_GROUP_PREFIX_RE,
    _ECHOED_BOT_PREFIX_RE,
)

_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")


def is_dirty_assistant_text(text: str) -> bool:
    """Return ``True`` if ``text`` contains leaked markup or echoed prefixes."""
    if not text:
        return False
    return any(pattern.search(text) is not None for pattern in _DIRTY_PATTERNS)


def clean_assistant_text(text: str) -> str:
    """Strip leaked system/tool tags and echoed speaker prefixes from assistant text."""
    if not text:
        return ""
    cleaned = text
    for pattern in _DIRTY_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = _TRAILING_SPACES_RE.sub("\n", cleaned)
    cleaned = _MULTI_BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()
