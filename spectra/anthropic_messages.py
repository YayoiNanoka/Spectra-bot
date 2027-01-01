"""Pure-function Anthropic ``/v1/messages`` protocol adapter.

Translates Spectra's OpenAI-style chat messages, tool specifications, and
reasoning effort settings into Anthropic Messages API request payloads, and
parses Anthropic responses and token usage back into Spectra's normalized
models without requiring the third-party ``anthropic`` SDK.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from spectra.model_transport import TokenUsage as TransportTokenUsage
from spectra.providers import _EMBEDDING_VERSION_SEGMENT_RE

ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MAX_TOKENS = 4096

_EFFORT_BUDGET_TOKENS: dict[str, int] = {
    "low": 1024,
    "medium": 4096,
    "high": 12288,
}

_THINKING_UNSUPPORTED_KEYWORDS: tuple[str, ...] = (
    "thinking",
    "budget",
    "effort",
)

_TEMPERATURE_UNSUPPORTED_KEYWORDS: tuple[str, ...] = ("temperature",)

_RETRYABLE_ANTHROPIC_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "overloaded_error",
        "rate_limit_error",
        "api_error",
    }
)

_STOP_REASON_MAP: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
}

_DATA_URI_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$",
    re.IGNORECASE | re.DOTALL,
)


def _non_neg_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


def resolve_anthropic_messages_url(base_url: str) -> str:
    """Resolve the full Anthropic ``/v1/messages`` POST endpoint URL.

    - If ``base_url`` already ends with ``/messages``, return it normalized
      (without trailing slash).
    - If its path already contains a version segment (matching
      ``_EMBEDDING_VERSION_SEGMENT_RE``, e.g. ``/v1``), append ``/messages``.
    - Otherwise append ``/v1/messages``.
    """
    raw = (base_url or "").strip()
    if not raw:
        return ""

    parsed: httpx.URL | None = None
    try:
        parsed = httpx.URL(raw)
    except httpx.InvalidURL:
        parsed = None

    if (
        parsed is None
        or parsed.scheme.lower() not in ("http", "https")
        or not parsed.host
    ):
        stripped = raw.rstrip("/")
        if stripped.endswith("/messages"):
            return stripped
        segments = [seg for seg in stripped.split("/") if seg]
        if any(_EMBEDDING_VERSION_SEGMENT_RE.match(seg) for seg in segments):
            return f"{stripped}/messages"
        return f"{stripped}/v1/messages"

    path = parsed.path.rstrip("/")
    if path.endswith("/messages"):
        return str(parsed.copy_with(path=path))

    segments = [seg for seg in path.split("/") if seg]
    if any(_EMBEDDING_VERSION_SEGMENT_RE.match(seg) for seg in segments):
        new_path = f"{path}/messages"
    else:
        new_path = f"{path}/v1/messages"
    return str(parsed.copy_with(path=new_path))


def is_thinking_unsupported_error(status_code: int | None, error_body: str) -> bool:
    """Return True if an HTTP 400 error indicates unsupported thinking params."""
    if status_code != 400:
        return False
    low = (error_body or "").lower()
    return any(kw in low for kw in _THINKING_UNSUPPORTED_KEYWORDS)


def is_temperature_unsupported_error(status_code: int | None, error_body: str) -> bool:
    """Return True if an HTTP 400 error indicates unsupported temperature param."""
    if status_code != 400:
        return False
    low = (error_body or "").lower()
    return any(kw in low for kw in _TEMPERATURE_UNSUPPORTED_KEYWORDS)


_RETRYABLE_ANTHROPIC_ERROR_TOKEN_RE = re.compile(
    r"(?:^|[\s\"':{,])(overloaded_error|rate_limit_error|api_error)(?:$|[\s\"':,}])",
    re.IGNORECASE,
)
_ANTHROPIC_ERROR_HEAD_RE = re.compile(r"^[a-z0-9_]+$")


def is_retryable_anthropic_error(error_body: str) -> bool:
    """Return True if an Anthropic error body represents a transient server error."""
    low = (error_body or "").strip().lower()
    if not low:
        return False
    if ":" in low:
        head = low.split(":", 1)[0].strip()
        if _ANTHROPIC_ERROR_HEAD_RE.fullmatch(head):
            return head in _RETRYABLE_ANTHROPIC_ERROR_TYPES
    if _ANTHROPIC_ERROR_HEAD_RE.fullmatch(low):
        return low in _RETRYABLE_ANTHROPIC_ERROR_TYPES
    return _RETRYABLE_ANTHROPIC_ERROR_TOKEN_RE.search(low) is not None


def _convert_tool_spec(tool: Any) -> dict[str, Any]:
    """Convert a ``ToolSpec`` or OpenAI tool dict into an Anthropic tool dict."""
    if isinstance(tool, Mapping):
        if "input_schema" in tool and "name" in tool:
            name = str(tool.get("name") or "")
            description = str(tool.get("description") or "")
            raw_schema = tool.get("input_schema")
        else:
            raw_func = tool.get("function")
            func = raw_func if isinstance(raw_func, Mapping) else tool
            name = str(func.get("name") or "")
            description = str(func.get("description") or "")
            raw_schema = func.get("parameters")
    else:
        name = str(getattr(tool, "name", "") or "")
        description = str(getattr(tool, "description", "") or "")
        raw_schema = getattr(tool, "parameters", None)

    if isinstance(raw_schema, Mapping) and raw_schema:
        schema = copy.deepcopy(dict(raw_schema))
        if "type" not in schema:
            schema["type"] = "object"
        if schema.get("type") == "object" and "properties" not in schema:
            schema["properties"] = {}
    else:
        schema = {"type": "object", "properties": {}}

    out: dict[str, Any] = {
        "name": name,
        "input_schema": schema,
    }
    if description:
        out["description"] = description
    return out


def _extract_plain_text(content: Any) -> str:
    """Extract concatenated text from a string, content block list, or fallback."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "text" in item and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False, default=str)
    return str(content)


def _convert_image_url_part(part: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert an OpenAI ``image_url`` content part to an Anthropic ``image`` block."""
    image_url = part.get("image_url")
    url = (
        image_url.get("url")
        if isinstance(image_url, Mapping)
        else (image_url if isinstance(image_url, str) else "")
    )
    if not isinstance(url, str) or not url.strip():
        return None
    url = url.strip()
    m = _DATA_URI_RE.match(url)
    if m:
        media_type = m.group(1).lower()
        b64_data = "".join(m.group(2).split())
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": b64_data,
            },
        }
    return {
        "type": "image",
        "source": {
            "type": "url",
            "url": url,
        },
    }


def _convert_user_content_blocks(content: Any) -> list[dict[str, Any]]:
    """Convert user (or mid-stream system) message content into Anthropic blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    blocks.append({"type": "text", "text": item})
                continue
            if not isinstance(item, Mapping):
                text = str(item)
                if text:
                    blocks.append({"type": "text", "text": text})
                continue
            btype = item.get("type")
            if btype == "text":
                text = item.get("text")
                if isinstance(text, str) and text:
                    blocks.append({"type": "text", "text": text})
            elif btype == "image_url":
                converted = _convert_image_url_part(item)
                if converted is not None:
                    blocks.append(converted)
            elif btype in ("image", "tool_result", "document"):
                blocks.append(copy.deepcopy(dict(item)))
            elif isinstance(item.get("text"), str) and item["text"]:
                blocks.append({"type": "text", "text": item["text"]})
        return blocks
    text = _extract_plain_text(content)
    return [{"type": "text", "text": text}] if text else []


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return copy.deepcopy(dict(raw_args))
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, dict):
                return decoded
            return {"value": decoded}
        except json.JSONDecodeError:
            return {"_raw": stripped}
    return {}


def _flatten_tool_use_text(name: str, tool_input: Any) -> str:
    if isinstance(tool_input, str):
        args_str = tool_input.strip() or "{}"
    else:
        args_str = json.dumps(tool_input or {}, ensure_ascii=False, default=str)
    return f"[工具调用 {name or 'tool'}] {args_str}"


def _convert_assistant_blocks(
    msg: Mapping[str, Any],
    *,
    has_tools: bool,
    disable_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Convert an assistant message into Anthropic content blocks.

    When ``_anthropic_content`` is present, preserves ``thinking`` and
    ``redacted_thinking`` blocks verbatim (including ``signature`` even when
    ``thinking == ""``) unless ``disable_thinking=True``, and filters
    ``tool_use`` blocks against surviving ``tool_calls`` IDs.
    """
    raw_tool_calls = msg.get("tool_calls")
    allowed_tool_ids: set[str] | None = None
    if isinstance(raw_tool_calls, list):
        allowed_tool_ids = {
            str(tc.get("id"))
            for tc in raw_tool_calls
            if isinstance(tc, Mapping) and tc.get("id")
        }
    elif "tool_calls" not in msg:
        allowed_tool_ids = set()

    anthropic_raw = msg.get("_anthropic_content")
    if isinstance(anthropic_raw, list) and anthropic_raw:
        blocks: list[dict[str, Any]] = []
        for raw_block in anthropic_raw:
            if not isinstance(raw_block, Mapping):
                continue
            block = copy.deepcopy(dict(raw_block))
            btype = block.get("type")
            if btype in ("thinking", "redacted_thinking"):
                if not disable_thinking:
                    # Preserve thinking blocks & signature verbatim when enabled.
                    blocks.append(block)
            elif btype == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    blocks.append(block)
            elif btype == "tool_use":
                tid = str(block.get("id") or "")
                if allowed_tool_ids is not None and tid not in allowed_tool_ids:
                    continue
                if has_tools:
                    if not isinstance(block.get("input"), Mapping):
                        block["input"] = _parse_tool_arguments(block.get("input"))
                    blocks.append(block)
                else:
                    blocks.append(
                        {
                            "type": "text",
                            "text": _flatten_tool_use_text(
                                str(block.get("name") or ""),
                                block.get("input"),
                            ),
                        }
                    )
            else:
                blocks.append(block)
        return blocks

    blocks = []
    content = msg.get("content")
    if isinstance(content, str):
        if content:
            blocks.append({"type": "text", "text": content})
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, Mapping):
                btype = item.get("type")
                if btype in ("thinking", "redacted_thinking"):
                    if not disable_thinking:
                        blocks.append(copy.deepcopy(dict(item)))
                elif btype == "text":
                    text = item.get("text")
                    if isinstance(text, str) and text:
                        blocks.append({"type": "text", "text": text})
            elif isinstance(item, str) and item:
                blocks.append({"type": "text", "text": item})

    if isinstance(raw_tool_calls, list):
        for tc in raw_tool_calls:
            if not isinstance(tc, Mapping):
                continue
            tc_id = str(tc.get("id") or "").strip()
            func = tc.get("function")
            if isinstance(func, Mapping):
                tc_name = str(func.get("name") or "")
                tc_args = func.get("arguments")
            else:
                tc_name = str(tc.get("name") or "")
                tc_args = tc.get("arguments")
            if has_tools:
                if not tc_id:
                    continue
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc_id,
                        "name": tc_name,
                        "input": _parse_tool_arguments(tc_args),
                    }
                )
            else:
                blocks.append(
                    {
                        "type": "text",
                        "text": _flatten_tool_use_text(tc_name, tc_args),
                    }
                )
    return blocks


def _order_user_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure ``tool_result`` blocks always precede text/other blocks in a user turn."""
    tool_results = [b for b in blocks if b.get("type") == "tool_result"]
    others = [b for b in blocks if b.get("type") != "tool_result"]
    return tool_results + others


def _find_last_cacheable_block(blocks: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the last block in ``blocks`` eligible for ``cache_control``."""
    for block in reversed(blocks):
        if block.get("type") not in ("thinking", "redacted_thinking"):
            return block
    return None


def _apply_prompt_cache_breakpoints(
    system_blocks: list[dict[str, Any]],
    anthropic_messages: list[dict[str, Any]],
    *,
    prompt_cache_ttl: str = "5m",
) -> None:
    """Place at most 2 exact ``ephemeral`` cache breakpoints.

    1. Last block of top-level ``system`` (tools precede system and are cached
       automatically as part of the prefix).
    2. Last stable message:
       - During a tool loop (final message is ``user`` with ``tool_result``):
         last ``tool_result`` block in that final ``user`` message.
       - During a normal chat turn: last cacheable block in the ``assistant``
         message immediately preceding the final dynamic ``user`` message
         (never on the final dynamic ``user`` text message itself).
    """
    ttl = (prompt_cache_ttl or "").strip().lower()
    cache_tag: dict[str, Any] = (
        {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}
    )

    if system_blocks:
        system_blocks[-1]["cache_control"] = dict(cache_tag)

    if not anthropic_messages:
        return

    last_msg = anthropic_messages[-1]
    last_blocks = last_msg.get("content")
    if last_msg.get("role") == "user" and isinstance(last_blocks, list):
        last_tool_result = next(
            (b for b in reversed(last_blocks) if b.get("type") == "tool_result"),
            None,
        )
        if last_tool_result is not None:
            last_tool_result["cache_control"] = dict(cache_tag)
            return

    # Normal turn: place breakpoint on the stable assistant message before the
    # final dynamic user message (never on anthropic_messages[-1]).
    for idx in range(len(anthropic_messages) - 2, -1, -1):
        candidate = anthropic_messages[idx]
        if candidate.get("role") != "assistant":
            continue
        cand_blocks = candidate.get("content")
        if isinstance(cand_blocks, list):
            target = _find_last_cacheable_block(cand_blocks)
            if target is not None:
                target["cache_control"] = dict(cache_tag)
                return


def build_anthropic_request(
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Any] = (),
    max_tokens: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str = "",
    reasoning_effort_overridden: bool = False,
    extra_body: Mapping[str, Any] | None = None,
    prompt_cache: bool = True,
    prompt_cache_ttl: str = "5m",
    disable_thinking: bool = False,
    disable_temperature: bool = False,
) -> dict[str, Any]:
    """Build a strict Anthropic ``/v1/messages`` JSON request payload."""
    anthropic_tools = [_convert_tool_spec(t) for t in tools]
    has_tools = bool(anthropic_tools)
    effort_norm = (reasoning_effort or "").strip().lower()
    strip_thinking_blocks = disable_thinking or (
        reasoning_effort_overridden and effort_norm in ("none", "minimal")
    )

    system_blocks: list[dict[str, Any]] = []
    converted: list[tuple[str, list[dict[str, Any]]]] = []
    in_leading_system = True

    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        if in_leading_system and role == "system":
            text = _extract_plain_text(msg.get("content"))
            if text:
                system_blocks.append({"type": "text", "text": text})
            continue
        in_leading_system = False

        if role == "system":
            blocks = _convert_user_content_blocks(msg.get("content"))
            if blocks:
                converted.append(("user", blocks))
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "").strip()
            content_str = _extract_plain_text(msg.get("content"))
            if has_tools:
                converted.append(
                    (
                        "user",
                        [
                            {
                                "type": "tool_result",
                                "tool_use_id": tc_id,
                                "content": content_str,
                            }
                        ],
                    )
                )
            else:
                label = tc_id or "tool"
                converted.append(
                    (
                        "user",
                        [
                            {
                                "type": "text",
                                "text": f"[工具结果 {label}] {content_str}",
                            }
                        ],
                    )
                )
        elif role == "assistant":
            blocks = _convert_assistant_blocks(
                msg,
                has_tools=has_tools,
                disable_thinking=strip_thinking_blocks,
            )
            if blocks:
                converted.append(("assistant", blocks))
        else:
            # Default / user
            blocks = _convert_user_content_blocks(msg.get("content"))
            if blocks:
                converted.append(("user", blocks))

    # Merge adjacent same-role messages.
    merged: list[dict[str, Any]] = []
    for role, blocks in converted:
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"].extend(blocks)
        else:
            merged.append({"role": role, "content": list(blocks)})

    # Ensure tool_result blocks always precede text blocks in user turns.
    for m in merged:
        if m["role"] == "user":
            m["content"] = _order_user_blocks(m["content"])

    # Boundary guards: must start with user and end with user (no assistant prefill).
    if not merged:
        merged.append({"role": "user", "content": [{"type": "text", "text": "."}]})
    else:
        if merged[0]["role"] != "user":
            merged.insert(
                0,
                {"role": "user", "content": [{"type": "text", "text": "."}]},
            )
        if merged[-1]["role"] == "assistant":
            merged.append({"role": "user", "content": [{"type": "text", "text": "."}]})

    if prompt_cache:
        _apply_prompt_cache_breakpoints(
            system_blocks, merged, prompt_cache_ttl=prompt_cache_ttl
        )

    reply_max_tokens = (
        int(max_tokens)
        if max_tokens is not None and int(max_tokens) > 0
        else DEFAULT_ANTHROPIC_MAX_TOKENS
    )

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": reply_max_tokens,
        "messages": merged,
    }
    if system_blocks:
        payload["system"] = system_blocks
    if anthropic_tools:
        payload["tools"] = anthropic_tools
        payload["tool_choice"] = {"type": "auto"}
    if temperature is not None:
        payload["temperature"] = float(temperature)

    user_extra = copy.deepcopy(dict(extra_body)) if extra_body else {}
    for k, v in user_extra.items():
        if k not in ("model", "messages"):
            payload[k] = v

    if disable_thinking:
        for key in (
            "thinking",
            "output_config",
            "reasoning_effort",
            "reasoning",
        ):
            payload.pop(key, None)
    elif reasoning_effort_overridden and effort_norm in ("none", "minimal"):
        for key in (
            "thinking",
            "output_config",
            "reasoning_effort",
            "reasoning",
        ):
            payload.pop(key, None)
        payload["max_tokens"] = reply_max_tokens
    else:
        user_explicit_thinking = (
            "thinking" in user_extra or "output_config" in user_extra
        )
        if not user_explicit_thinking:
            if effort_norm in ("none", "minimal"):
                payload["thinking"] = {"type": "disabled"}
            elif effort_norm in _EFFORT_BUDGET_TOKENS:
                budget = _EFFORT_BUDGET_TOKENS[effort_norm]
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }
                payload["max_tokens"] = reply_max_tokens + budget
                payload.pop("temperature", None)
                if anthropic_tools:
                    payload["tool_choice"] = {"type": "auto"}
        else:
            thinking_cfg = payload.get("thinking")
            thinking_type = (
                str(thinking_cfg.get("type") or "").strip().lower()
                if isinstance(thinking_cfg, Mapping)
                else ""
            )
            if thinking_type and thinking_type != "disabled":
                if thinking_type == "enabled":
                    budget = _non_neg_int(thinking_cfg.get("budget_tokens"))
                    if budget > 0 and int(payload["max_tokens"]) <= budget:
                        payload["max_tokens"] = reply_max_tokens + budget
                payload.pop("temperature", None)
                if anthropic_tools:
                    payload["tool_choice"] = {"type": "auto"}

    if disable_temperature:
        payload.pop("temperature", None)

    return payload


def parse_anthropic_usage(data: Mapping[str, Any]) -> TransportTokenUsage:
    """Parse Anthropic usage into Spectra's inclusive ``TokenUsage`` convention.

    Anthropic's ``input_tokens`` excludes cached tokens, so:
    - ``total_input = input + cache_creation + cache_read``
    - ``cached_tokens = cache_read_input_tokens``
    - ``output_tokens = output_tokens``
    - ``reasoning_tokens = output_tokens_details.thinking_tokens`` (if present, else 0)
    """
    if not isinstance(data, Mapping):
        return TransportTokenUsage()
    raw_usage = data.get("usage")
    usage = raw_usage if isinstance(raw_usage, Mapping) else data

    in_tok = _non_neg_int(usage.get("input_tokens"))
    cache_creation = _non_neg_int(usage.get("cache_creation_input_tokens"))
    cache_read = _non_neg_int(usage.get("cache_read_input_tokens"))
    out_tok = _non_neg_int(usage.get("output_tokens"))

    total_input = in_tok + cache_creation + cache_read
    otd = usage.get("output_tokens_details")
    reasoning_tok = (
        _non_neg_int(otd.get("thinking_tokens")) if isinstance(otd, Mapping) else 0
    )
    return TransportTokenUsage(
        input_tokens=total_input,
        cached_tokens=cache_read,
        output_tokens=out_tok,
        reasoning_tokens=reasoning_tok,
        total_tokens=total_input + out_tok,
        cache_creation_tokens=cache_creation,
    )


@dataclass(slots=True, frozen=True)
class ParsedAnthropicToolCall:
    """Tool use block parsed from an Anthropic response."""

    id: str
    name: str
    arguments: str


@dataclass(slots=True, frozen=True)
class ParsedAnthropicResponse:
    """Normalized fields extracted from an Anthropic ``/v1/messages`` JSON body."""

    content: str
    tool_calls: tuple[ParsedAnthropicToolCall, ...] = ()
    reasoning_content: str | None = None
    model: str = ""
    finish_reason: str | None = None
    usage: TransportTokenUsage = field(default_factory=TransportTokenUsage)
    raw_blocks: list[dict[str, Any]] = field(default_factory=list)


def is_anthropic_error_body(data: Mapping[str, Any]) -> tuple[bool, str]:
    """Detect Anthropic error payloads even when returned with HTTP 200."""
    if not isinstance(data, Mapping):
        return False, ""
    if data.get("type") == "error":
        err = data.get("error")
        if isinstance(err, Mapping):
            etype = str(err.get("type") or "error")
            emsg = str(err.get("message") or "")
            return True, f"{etype}: {emsg}" if emsg else etype
        return True, json.dumps(data, ensure_ascii=False, default=str)
    return False, ""


def parse_anthropic_response(
    data: Mapping[str, Any],
    requested_model: str = "",
) -> ParsedAnthropicResponse:
    """Parse an Anthropic ``/v1/messages`` JSON response dict."""
    raw_content = data.get("content")
    raw_blocks: list[dict[str, Any]] = (
        [copy.deepcopy(dict(b)) for b in raw_content if isinstance(b, Mapping)]
        if isinstance(raw_content, list)
        else []
    )

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ParsedAnthropicToolCall] = []
    seen_ids: set[str] = set()
    synth_counter = 0

    for block in raw_blocks:
        btype = block.get("type")
        if btype == "text":
            t = block.get("text")
            if isinstance(t, str):
                text_parts.append(t)
        elif btype == "thinking":
            th = block.get("thinking")
            if isinstance(th, str) and th:
                thinking_parts.append(th)
        elif btype == "tool_use":
            raw_id = block.get("id")
            tc_id = "" if raw_id is None else str(raw_id).strip()
            if not tc_id or tc_id in seen_ids:
                while True:
                    synth_counter += 1
                    candidate = f"toolu_{synth_counter}"
                    if candidate not in seen_ids:
                        tc_id = candidate
                        break
            seen_ids.add(tc_id)
            block["id"] = tc_id
            tc_name = str(block.get("name") or "")
            raw_input = block.get("input")
            if isinstance(raw_input, Mapping):
                args_str = json.dumps(raw_input, ensure_ascii=False)
            elif raw_input is None:
                args_str = "{}"
            elif isinstance(raw_input, str):
                args_str = raw_input
            else:
                args_str = json.dumps(raw_input, ensure_ascii=False, default=str)
            tool_calls.append(
                ParsedAnthropicToolCall(id=tc_id, name=tc_name, arguments=args_str)
            )

    raw_stop = data.get("stop_reason")
    finish_reason: str | None = None
    if isinstance(raw_stop, str) and raw_stop.strip():
        finish_reason = _STOP_REASON_MAP.get(raw_stop.strip(), raw_stop.strip())

    model = str(data.get("model") or requested_model)
    usage = parse_anthropic_usage(data)

    return ParsedAnthropicResponse(
        content="".join(text_parts),
        tool_calls=tuple(tool_calls),
        reasoning_content="\n".join(thinking_parts) if thinking_parts else None,
        model=model,
        finish_reason=finish_reason,
        usage=usage,
        raw_blocks=raw_blocks,
    )
