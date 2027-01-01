"""Unified model HTTP execution, retry, redaction, and observability layer."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal, Self

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import wait_base

from spectra.log_system import redact_secrets
from spectra.providers import OpenAICompatProfile, resolve_decision_endpoint
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)
ModelCallStatus = Literal["ok", "http_error", "timeout", "request_error"]
DEFAULT_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset(
    {408, 409, 429, 500, 502, 503, 504, 529}
)
_DATA_IMAGE_B64_RE = re.compile(
    r"data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\r\n\t ]+)", re.IGNORECASE
)
_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "x_api_key",
        "api_key",
        "access_token",
        "auth_token",
        "webui_token",
        "x_auth_token",
        "refresh_token",
        "client_secret",
        "password",
    }
)
_PRIMITIVE_NON_USAGE = (
    bool,
    int,
    float,
    str,
    bytes,
    bytearray,
    list,
    tuple,
    set,
    frozenset,
)


def _is_sensitive_key(key: Any) -> bool:
    return str(key).strip().lower().replace("-", "_") in _SENSITIVE_KEYS


def _non_neg_int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    val = getattr(obj, key, None)
    if val is not None:
        return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, Mapping) and key in extra:
        return extra[key]
    return None


def _first_pos_int(*vals: Any) -> int:
    return next((n for v in vals if (n := _non_neg_int(v)) is not None and n > 0), 0)


@dataclass(slots=True, frozen=True)
class TokenUsage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cache_creation_tokens: int = 0


def parse_token_usage(usage_obj: Any) -> TokenUsage:
    """Parse token usage from a provider dict or SDK/slotted usage object."""
    if usage_obj is None or isinstance(usage_obj, _PRIMITIVE_NON_USAGE):
        return TokenUsage()
    in_tok = _first_pos_int(
        _get(usage_obj, "input_tokens"), _get(usage_obj, "prompt_tokens")
    )
    out_tok = _first_pos_int(
        _get(usage_obj, "output_tokens"), _get(usage_obj, "completion_tokens")
    )
    ptd = _get(usage_obj, "prompt_tokens_details")
    itd = _get(usage_obj, "input_tokens_details")
    cached = _first_pos_int(
        _get(ptd, "cached_tokens") if ptd is not None else None,
        _get(itd, "cached_tokens") if itd is not None else None,
        _get(usage_obj, "prompt_cache_hit_tokens"),
        _get(usage_obj, "cached_tokens"),
        _get(usage_obj, "cache_read_input_tokens"),
    )
    cache_creation = _first_pos_int(
        _get(usage_obj, "cache_creation_input_tokens"),
        _get(usage_obj, "cache_creation_tokens"),
    )
    ctd = _get(usage_obj, "completion_tokens_details")
    otd = _get(usage_obj, "output_tokens_details")
    reasoning = _first_pos_int(
        _get(ctd, "reasoning_tokens") if ctd is not None else None,
        _get(otd, "reasoning_tokens") if otd is not None else None,
        _get(usage_obj, "reasoning_tokens"),
    )
    total = _non_neg_int(_get(usage_obj, "total_tokens"))
    return TokenUsage(
        in_tok,
        cached,
        out_tok,
        reasoning,
        total if total is not None else in_tok + out_tok,
        cache_creation,
    )


def _strip_b64(text: str) -> str:
    if "base64," not in text.lower():
        return text

    def _repl(m: re.Match[str]) -> str:
        kb = max(1, ((len("".join(m.group(2).split())) * 3 // 4) + 512) // 1024)
        return f"<omitted base64 image: {m.group(1).lower()}, ~{kb} KB>"

    return _DATA_IMAGE_B64_RE.sub(_repl, text)


def _redact(text: str, secrets: Sequence[str] = ()) -> str:
    out = text
    for raw in secrets:
        if isinstance(raw, str):
            for v in (raw, raw.strip()):
                if v and v in out:
                    out = out.replace(v, "[REDACTED]")
    return redact_secrets(out)


def sanitize_text_for_trace(
    text: str, *, secrets: Sequence[str] = (), max_str_len: int = 16000
) -> str:
    if not text:
        return text
    cleaned = _redact(_strip_b64(text), secrets)
    if max_str_len > 0 and len(cleaned) > max_str_len:
        return f"{cleaned[:max_str_len]}... <truncated, original_len={len(cleaned)}>"
    return cleaned


def collect_config_secrets(config: Any, *extra_clients: Any) -> tuple[str, ...]:
    """Collect configured non-empty secret strings for error sanitization."""
    secrets: list[str] = []
    seen: set[str] = set()
    secret_attrs = (
        "api_key",
        "detective_api_key",
        "inspect_api_key",
        "access_token",
        "webui_token",
        "auth_token",
        "bot_token",
        "telegram_bot_token",
        "webhook_secret",
        "secret",
    )

    def _add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and s not in seen:
                seen.add(s)
                secrets.append(s)

    def _scan_obj(obj: Any) -> None:
        if obj is None:
            return
        for attr in secret_attrs:
            _add(getattr(obj, attr, None))

    if config is not None:
        _scan_obj(config)
        for sub_name in (
            "llm",
            "vision",
            "embedding",
            "jev",
            "director",
            "napcat",
            "webui",
            "owner_channel",
        ):
            sub = getattr(config, sub_name, None)
            _scan_obj(sub)
            presets = getattr(sub, "presets", None)
            if isinstance(presets, Mapping):
                for p in presets.values():
                    _scan_obj(p)
    for client in extra_clients:
        if client is not None:
            _scan_obj(getattr(client, "config", None))
            _scan_obj(getattr(client, "_config", None))
    return tuple(secrets)


def sanitize_error_body(
    text: str, *, secrets: Sequence[str] = (), max_len: int = 800
) -> str:
    if not text:
        return ""
    masked = _redact(_strip_b64(" ".join(text.split())), secrets)
    return f"{masked[:max_len]}..." if max_len > 0 and len(masked) > max_len else masked


def sanitize_payload_for_trace(
    obj: Any,
    *,
    secrets: Sequence[str] = (),
    max_str_len: int = 16000,
    max_depth: int = 32,
) -> Any:
    """Deep-copy and sanitize a JSON-like payload for safe trace persistence."""

    def _walk(val: Any, depth: int, seen: frozenset[int]) -> Any:
        if val is None or isinstance(val, bool | int | float):
            return val
        if isinstance(val, str):
            return sanitize_text_for_trace(
                val, secrets=secrets, max_str_len=max_str_len
            )
        if isinstance(val, bytes | bytearray):
            return f"<omitted bytes: {len(val)} B>"
        if isinstance(val, Mapping | list | tuple):
            obj_id = id(val)
            if obj_id in seen:
                return "<circular reference>"
            if depth >= max_depth:
                return "<truncated: max depth exceeded>"
            next_seen = seen | {obj_id}
            if isinstance(val, Mapping):
                return {
                    str(k): (
                        "[REDACTED]"
                        if _is_sensitive_key(k)
                        else _walk(v, depth + 1, next_seen)
                    )
                    for k, v in val.items()
                }
            return [_walk(x, depth + 1, next_seen) for x in val]
        return sanitize_text_for_trace(
            str(val), secrets=secrets, max_str_len=max_str_len
        )

    return _walk(obj, 0, frozenset())


def _extract_chat_output(
    data: Mapping[str, Any],
    *,
    reasoning_key: str = "reasoning_content",
    protocol: str = "openai_chat",
) -> tuple[str, str, str]:
    if protocol == "anthropic_messages":
        raw_content = data.get("content")
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        if isinstance(raw_content, list):
            for block in raw_content:
                if not isinstance(block, Mapping):
                    continue
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
                elif (
                    btype == "thinking"
                    and isinstance(block.get("thinking"), str)
                    and block["thinking"]
                ):
                    thinking_parts.append(block["thinking"])
        raw_stop = data.get("stop_reason")
        stop_map = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
            "max_tokens": "length",
        }
        finish_reason = (
            stop_map.get(raw_stop.strip(), raw_stop.strip())
            if isinstance(raw_stop, str) and raw_stop.strip()
            else ""
        )
        return "".join(text_parts), "\n".join(thinking_parts), finish_reason

    choices = data.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], Mapping)
    ):
        return "", "", ""
    fr_raw = choices[0].get("finish_reason")
    finish_reason = fr_raw.strip() if isinstance(fr_raw, str) else ""
    msg = choices[0].get("message")
    if not isinstance(msg, Mapping):
        return "", "", finish_reason
    content = msg.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            t
            for item in content
            if isinstance(item, Mapping) and isinstance(t := item.get("text"), str)
        )
    else:
        text = ""
    reasoning = next(
        (
            v
            for k in dict.fromkeys((reasoning_key, "reasoning_content", "reasoning"))
            if isinstance(v := msg.get(k), str) and v
        ),
        "",
    )
    return text, reasoning, finish_reason


def _extract_chat_tool_calls(
    data: Mapping[str, Any],
    *,
    protocol: str = "openai_chat",
) -> list[dict[str, Any]] | None:
    if protocol == "anthropic_messages":
        raw_content = data.get("content")
        if not isinstance(raw_content, list):
            return None
        out: list[dict[str, Any]] = []
        for block in raw_content:
            if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                continue
            raw_input = block.get("input")
            args = (
                json.dumps(raw_input, ensure_ascii=False, default=str)
                if not isinstance(raw_input, str)
                else raw_input
            )
            out.append(
                {
                    "id": str(block.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": args,
                    },
                }
            )
        return out or None

    choices = data.get("choices")
    if (
        isinstance(choices, list)
        and choices
        and isinstance(choices[0], Mapping)
        and isinstance(msg := choices[0].get("message"), Mapping)
        and isinstance(tcs := msg.get("tool_calls"), list)
        and tcs
    ):
        return tcs
    return None


@dataclass(slots=True, frozen=True)
class ModelCallEvent:
    scene: str
    role_label: str
    protocol: str
    provider_host: str
    endpoint_path: str
    model: str
    status: ModelCallStatus
    http_status: int | None
    started_at: float
    latency_ms: float
    usage: TokenUsage
    request_payload: Any
    response_payload: Any
    reasoning_content: str
    output_text: str
    error_code: str
    error_body: str
    trace_id: str | None = None
    session_key: str | None = None
    tool_calls: Any = None


_UNSET: Any = object()


ModelCallObserver = Callable[[ModelCallEvent], Awaitable[None] | None]
ModelCallSink = ModelCallObserver | list[ModelCallEvent]

_TRACE_ID_VAR: ContextVar[str | None] = ContextVar(
    "spectra_model_trace_id", default=None
)
_SESSION_KEY_VAR: ContextVar[str | None] = ContextVar(
    "spectra_model_session_key", default=None
)
_PERSONA_ID_VAR: ContextVar[str | None] = ContextVar(
    "spectra_model_persona_id", default=None
)
_EVENT_SINKS_VAR: ContextVar[tuple[ModelCallSink, ...]] = ContextVar(
    "spectra_model_event_sinks", default=()
)
_GLOBAL_OBSERVER: ModelCallObserver | None = None


def get_current_persona_id() -> str | None:
    """Return the active ``persona_id`` bound in :func:`model_call_scope`, if any."""
    return _PERSONA_ID_VAR.get()


def get_current_session_key() -> str | None:
    """Return the active ``session_key`` bound in :func:`model_call_scope`, if any."""
    return _SESSION_KEY_VAR.get()


def get_current_trace_id() -> str | None:
    """Return the active ``trace_id`` bound in :func:`model_call_scope`, if any."""
    return _TRACE_ID_VAR.get()


_OBSERVER_LOCK = threading.Lock()
_OBSERVER_STACK: list[tuple[int, ModelCallObserver]] = []
_EXTERNAL_BASE_OBSERVER: ModelCallObserver | None = None
_OBSERVER_NEXT_TOKEN = 0


def set_global_model_call_observer(
    cb: ModelCallObserver | None,
) -> ModelCallObserver | None:
    global _GLOBAL_OBSERVER, _EXTERNAL_BASE_OBSERVER
    with _OBSERVER_LOCK:
        prev = _GLOBAL_OBSERVER
        _GLOBAL_OBSERVER = cb
        if cb is None:
            _EXTERNAL_BASE_OBSERVER = None
            _OBSERVER_STACK.clear()
        elif not _OBSERVER_STACK:
            _EXTERNAL_BASE_OBSERVER = cb
        return prev


def register_global_model_call_observer(
    cb: ModelCallObserver,
    *,
    only_if_empty: bool = False,
) -> int | None:
    """Register a global observer and return an ownership token for safe removal."""
    global _GLOBAL_OBSERVER, _EXTERNAL_BASE_OBSERVER, _OBSERVER_NEXT_TOKEN
    with _OBSERVER_LOCK:
        if only_if_empty and _GLOBAL_OBSERVER is not None:
            return None
        if not _OBSERVER_STACK:
            _EXTERNAL_BASE_OBSERVER = _GLOBAL_OBSERVER
        _OBSERVER_NEXT_TOKEN += 1
        token = _OBSERVER_NEXT_TOKEN
        _OBSERVER_STACK.append((token, cb))
        _GLOBAL_OBSERVER = cb
        return token


def unregister_global_model_call_observer(token: int | None) -> bool:
    """Unregister a previously registered observer without restoring closed ones."""
    global _GLOBAL_OBSERVER
    if token is None:
        return False
    with _OBSERVER_LOCK:
        idx = next(
            (i for i, (t, _) in enumerate(_OBSERVER_STACK) if t == token),
            None,
        )
        if idx is None:
            return False
        _, removed_cb = _OBSERVER_STACK.pop(idx)
        if _GLOBAL_OBSERVER is removed_cb:
            _GLOBAL_OBSERVER = (
                _OBSERVER_STACK[-1][1] if _OBSERVER_STACK else _EXTERNAL_BASE_OBSERVER
            )
        return True


def get_global_model_call_observer() -> ModelCallObserver | None:
    return _GLOBAL_OBSERVER


@contextmanager
def model_call_scope(
    *,
    trace_id: Any = _UNSET,
    session_key: Any = _UNSET,
    persona_id: Any = _UNSET,
    sink: ModelCallSink | None = None,
) -> Iterator[None]:
    """Attach trace context and an optional event sink across async boundaries.

    Passing ``trace_id=None`` explicitly clears any inherited ``trace_id``
    (e.g. for background tasks spawned from an inbound request).
    """
    t_tok = _TRACE_ID_VAR.set(trace_id) if trace_id is not _UNSET else None
    s_tok = _SESSION_KEY_VAR.set(session_key) if session_key is not _UNSET else None
    p_tok = _PERSONA_ID_VAR.set(persona_id) if persona_id is not _UNSET else None
    k_tok = (
        _EVENT_SINKS_VAR.set((*_EVENT_SINKS_VAR.get(), sink))
        if sink is not None
        else None
    )
    try:
        yield
    finally:
        if k_tok is not None:
            _EVENT_SINKS_VAR.reset(k_tok)
        if p_tok is not None:
            _PERSONA_ID_VAR.reset(p_tok)
        if s_tok is not None:
            _SESSION_KEY_VAR.reset(s_tok)
        if t_tok is not None:
            _TRACE_ID_VAR.reset(t_tok)


async def _dispatch_observer(observer: ModelCallSink, event: ModelCallEvent) -> None:
    try:
        if isinstance(observer, list):
            observer.append(event)
            return
        res = observer(event)
        if inspect.isawaitable(res):
            await res
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning(
            "ModelCallEvent observer failed (scene=%s, model=%s).",
            event.scene,
            event.model,
            exc_info=True,
        )


def _observer_dedup_key(observer: ModelCallSink) -> Any:
    """Return a hashable identity key for deduplicating equivalent sinks."""
    self_obj = getattr(observer, "__self__", None)
    func_obj = getattr(observer, "__func__", None)
    if self_obj is not None and func_obj is not None:
        return ("bound", id(self_obj), func_obj)
    return ("obj", id(observer))


async def emit_model_call(event: ModelCallEvent) -> None:
    tid = event.trace_id if event.trace_id is not None else _TRACE_ID_VAR.get()
    skey = (
        event.session_key if event.session_key is not None else _SESSION_KEY_VAR.get()
    )
    ev = (
        replace(event, trace_id=tid, session_key=skey)
        if (tid != event.trace_id or skey != event.session_key)
        else event
    )
    seen_keys: set[Any] = set()
    targets: list[ModelCallSink] = []
    for candidate in (*_EVENT_SINKS_VAR.get(), _GLOBAL_OBSERVER):
        if candidate is None:
            continue
        key = _observer_dedup_key(candidate)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        targets.append(candidate)
    for target in targets:
        await _dispatch_observer(target, ev)


def build_httpx_timeout(timeout_sec: float) -> httpx.Timeout:
    t = max(0.05, float(timeout_sec))
    return httpx.Timeout(connect=min(10.0, t), read=t, write=min(10.0, t), pool=5.0)


def _extract_url_parts(url: str) -> tuple[str, str]:
    try:
        u = httpx.URL(url)
        return (u.host or "").lower().rstrip("."), u.path or ""
    except httpx.InvalidURL:
        return "", ""


def serialize_sdk_object(obj: Any, *, max_depth: int = 24) -> Any:
    """Convert an OpenAI SDK / Pydantic / mock response to JSON-safe data."""

    def _walk(val: Any, depth: int, seen: frozenset[int]) -> Any:
        if val is None or isinstance(val, bool | int | float | str):
            return val
        obj_id = id(val)
        if obj_id in seen:
            return "<circular reference>"
        if depth >= max_depth:
            return "<truncated: max depth exceeded>"
        next_seen = seen | {obj_id}
        if isinstance(val, Mapping):
            return {str(k): _walk(v, depth + 1, next_seen) for k, v in val.items()}
        if isinstance(val, list | tuple):
            return [_walk(v, depth + 1, next_seen) for v in val]
        dump = getattr(val, "model_dump", None)
        if callable(dump):
            try:
                return dump(mode="json", exclude_none=False)
            except Exception:
                try:
                    return dump()
                except Exception:
                    pass
        if hasattr(val, "__dict__"):
            return {
                str(k): _walk(v, depth + 1, next_seen)
                for k, v in vars(val).items()
                if not str(k).startswith("_")
            }
        return str(val)

    return _walk(obj, 0, frozenset())


def classify_sdk_exception(
    exc: BaseException,
    *,
    secrets: Sequence[str] = (),
) -> tuple[ModelCallStatus, int | None, str, str]:
    """Classify an OpenAI SDK / httpx exception into ModelCallEvent error fields."""
    resp = getattr(exc, "response", None)
    http_status = next(
        (
            v
            for v in (
                getattr(exc, "status_code", None),
                getattr(exc, "status", None),
                getattr(resp, "status_code", None) if resp is not None else None,
            )
            if isinstance(v, int) and not isinstance(v, bool)
        ),
        None,
    )
    raw_body = ""
    if resp is not None:
        txt = getattr(resp, "text", None)
        if isinstance(txt, str) and txt.strip():
            raw_body = txt
    if not raw_body and (body_attr := getattr(exc, "body", None)) is not None:
        raw_body = (
            body_attr
            if isinstance(body_attr, str)
            else json.dumps(body_attr, ensure_ascii=False, default=str)
        )
    err_body = sanitize_error_body(
        raw_body or f"{type(exc).__name__}: {exc}", secrets=secrets
    )
    ename = type(exc).__name__
    if (
        isinstance(exc, httpx.TimeoutException | TimeoutError)
        or ename == "APITimeoutError"
    ):
        return "timeout", http_status, f"timeout:{ename}", err_body
    if http_status is not None:
        return "http_error", http_status, f"http_{http_status}", err_body
    return "request_error", None, f"request_error:{ename}", err_body


async def emit_openai_sdk_call(
    *,
    scene: str,
    role_label: str,
    base_url: str,
    model: str,
    started_at: float,
    latency_ms: float,
    request_payload: Any,
    secrets: Sequence[str] = (),
    session_key: str | None = None,
    usage: TokenUsage | None = None,
    response_obj: Any = None,
    reasoning_content: str = "",
    output_text: str = "",
    tool_calls: Any = None,
    error: BaseException | None = None,
) -> None:
    """Emit a sanitized :class:`ModelCallEvent` for an OpenAI SDK completion."""
    ep = resolve_decision_endpoint(base_url, protocol="openai_chat") if base_url else ""
    host, path = _extract_url_parts(ep)
    if error is None:
        status, http_status, err_code, err_body = "ok", 200, "", ""
        res_s = (
            sanitize_payload_for_trace(
                serialize_sdk_object(response_obj), secrets=secrets
            )
            if response_obj is not None
            else None
        )
    else:
        status, http_status, err_code, err_body = classify_sdk_exception(
            error, secrets=secrets
        )
        res_s = None
    eff_sk = None if _SESSION_KEY_VAR.get() is not None else session_key
    await emit_model_call(
        ModelCallEvent(
            scene,
            role_label or scene,
            "openai_chat",
            host,
            path,
            model,
            status,  # type: ignore[arg-type]
            http_status,
            started_at,
            latency_ms,
            usage or TokenUsage(),
            sanitize_payload_for_trace(request_payload, secrets=secrets),
            res_s,
            sanitize_text_for_trace(reasoning_content, secrets=secrets),
            sanitize_text_for_trace(output_text, secrets=secrets),
            err_code,
            err_body,
            session_key=eff_sk,
            tool_calls=tool_calls,
        )
    )


def _collect_secrets(
    headers: Mapping[str, str], extra: Sequence[str] = ()
) -> tuple[str, ...]:
    items = [s for s in extra if isinstance(s, str) and s.strip()]
    for name, val in headers.items():
        if _is_sensitive_key(name) and isinstance(val, str) and (s := val.strip()):
            items.append(s)
            if s.lower().startswith("bearer ") and (tok := s[7:].strip()):
                items.append(tok)
    return tuple(dict.fromkeys(items))


@dataclass(slots=True, frozen=True)
class RetryPolicy:
    max_retries: int = 0
    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUS_CODES
    wait: wait_base | None = None
    retry_on_timeout: bool = True
    retry_on_read_timeout: bool = True
    retry_on_transport_error: bool = True
    retry_on_server_error: bool = True

    def is_status_retryable(self, status_code: int) -> bool:
        return status_code in self.retryable_statuses or (
            self.retry_on_server_error and 500 <= status_code < 600
        )


@dataclass(slots=True, frozen=True)
class TransportResponse:
    ok: bool
    status: ModelCallStatus
    http_status: int | None
    data: dict[str, Any] | None
    raw_text: str
    model: str
    usage: TokenUsage
    latency_ms: float
    request_payload: dict[str, Any]
    error_code: str = ""
    error_body: str = ""
    output_text: str = ""
    reasoning_content: str = ""
    finish_reason: str = ""


@dataclass(slots=True)
class _TransportFailure(Exception):
    status: ModelCallStatus
    http_status: int | None
    error_code: str
    error_body: str
    retryable: bool = False
    raw_text: str = ""

    def __str__(self) -> str:
        return self.error_body or self.error_code


class ModelHttpTransport:
    """Shared async JSON HTTP transport with retry, redaction, and telemetry."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        default_timeout_sec: float = 30.0,
    ) -> None:
        self._http_client = http_client
        self._owns_client = http_client is None
        self._default_timeout_sec = max(0.05, float(default_timeout_sec))

    @property
    def http_client(self) -> httpx.AsyncClient | None:
        return self._http_client

    def get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=build_httpx_timeout(self._default_timeout_sec)
            )
            self._owns_client = True
        return self._http_client

    async def aclose(self) -> None:
        if self._owns_client and self._http_client is not None:
            client, self._http_client = self._http_client, None
            await client.aclose()

    close = aclose

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        timeout_sec: float,
        retry_policy: RetryPolicy | None = None,
        scene: str,
        role_label: str = "",
        protocol: str = "openai_chat",
        model: str = "",
        usage_kind: str | None = None,
        usage_callback: UsageCallback | None = None,
        usage_extractor: Callable[[Mapping[str, Any]], TokenUsage] | None = None,
        strip_response_format_on_400: bool = False,
        secrets: Sequence[str] = (),
        reasoning_key: str = "reasoning_content",
    ) -> TransportResponse:
        policy = retry_policy or RetryPolicy(max_retries=0)
        host, path = _extract_url_parts(url)
        eff_secrets = _collect_secrets(headers, secrets)
        send_headers = dict(headers)
        if "content-type" not in {k.lower() for k in send_headers}:
            send_headers["Content-Type"] = "application/json"

        sent_payload: dict[str, Any] = dict(payload)
        started_wall, started_mono = time.time(), time.monotonic()

        async def _finish(
            ok: bool,
            status: ModelCallStatus,
            *,
            http_status: int | None = None,
            data: dict[str, Any] | None = None,
            raw_text: str = "",
            actual_model: str = model,
            usage: TokenUsage = TokenUsage(),
            error_code: str = "",
            error_body: str = "",
            output_text: str = "",
            reasoning_content: str = "",
            finish_reason: str = "",
            tool_calls: Any = None,
        ) -> TransportResponse:
            ms = max(0.0, (time.monotonic() - started_mono) * 1000.0)
            if usage_callback is not None and usage_kind:
                rec = UsageRecord(
                    usage_kind,
                    scene,
                    actual_model or usage_kind,
                    ok,
                    False,
                    usage.input_tokens,
                    usage.cached_tokens,
                    usage.output_tokens,
                    usage.reasoning_tokens,
                    ms,
                    cache_creation_tokens=usage.cache_creation_tokens,
                )
                await emit_usage(usage_callback, rec)
            req_s = sanitize_payload_for_trace(sent_payload, secrets=eff_secrets)
            res_s = (
                sanitize_payload_for_trace(data, secrets=eff_secrets)
                if data is not None
                else None
            )
            await emit_model_call(
                ModelCallEvent(
                    scene,
                    role_label or scene,
                    protocol,
                    host,
                    path,
                    actual_model,
                    status,
                    http_status,
                    started_wall,
                    ms,
                    usage,
                    req_s,
                    res_s,
                    sanitize_text_for_trace(reasoning_content, secrets=eff_secrets),
                    sanitize_text_for_trace(output_text, secrets=eff_secrets),
                    error_code,
                    error_body,
                    tool_calls=tool_calls,
                )
            )
            return TransportResponse(
                ok,
                status,
                http_status,
                data,
                raw_text,
                actual_model,
                usage,
                ms,
                sent_payload,
                error_code,
                error_body,
                output_text,
                reasoning_content,
                finish_reason,
            )

        try:
            body_bytes = json.dumps(
                sent_payload, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        except Exception as exc:
            return await _finish(
                False,
                "request_error",
                error_code=f"serialize_error:{type(exc).__name__}",
                error_body=sanitize_error_body(str(exc), secrets=eff_secrets),
            )

        client = self.get_http_client()
        max_attempts = max(0, int(policy.max_retries)) + 1

        def _log_retry(rs: RetryCallState) -> None:
            exc = rs.outcome.exception() if rs.outcome else None
            detail = (
                sanitize_error_body(str(exc), secrets=eff_secrets)
                if exc is not None
                else "UnknownError"
            )
            logger.warning(
                "Model HTTP retrying (scene=%s, model=%s, host=%s, attempt=%d/%d): %s",
                scene,
                model,
                host,
                rs.attempt_number,
                policy.max_retries,
                detail,
            )

        def _exc_fail(
            status: ModelCallStatus, prefix: str, exc: Exception, retryable: bool
        ) -> _TransportFailure:
            return _TransportFailure(
                status,
                None,
                f"{prefix}:{type(exc).__name__}",
                sanitize_error_body(
                    f"{type(exc).__name__}: {exc}", secrets=eff_secrets
                ),
                retryable=retryable,
            )

        async def _attempt() -> httpx.Response:
            nonlocal sent_payload, body_bytes
            attempt_started = time.monotonic()
            try:
                resp = await client.post(
                    url,
                    content=body_bytes,
                    headers=send_headers,
                    timeout=build_httpx_timeout(timeout_sec),
                )
                if (
                    resp.status_code == 400
                    and strip_response_format_on_400
                    and "response_format" in sent_payload
                ):
                    low = resp.text.lower()
                    rem = timeout_sec - (time.monotonic() - attempt_started)
                    if ("response_format" in low or "json_object" in low) and rem > 0.1:
                        logger.info(
                            "Endpoint rejected response_format (scene=%s, model=%s, "
                            "host=%s); retrying once without it.",
                            scene,
                            model,
                            host,
                        )
                        sent_payload = {
                            k: v
                            for k, v in sent_payload.items()
                            if k != "response_format"
                        }
                        body_bytes = json.dumps(
                            sent_payload, ensure_ascii=False, allow_nan=False
                        ).encode("utf-8")
                        resp = await client.post(
                            url,
                            content=body_bytes,
                            headers=send_headers,
                            timeout=build_httpx_timeout(rem),
                        )
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, TimeoutError) as exc:
                raise _exc_fail(
                    "timeout",
                    "timeout",
                    exc,
                    policy.retry_on_timeout
                    and (
                        policy.retry_on_read_timeout
                        or not isinstance(exc, httpx.ReadTimeout)
                    )
                    and max_attempts > 1,
                ) from None
            except httpx.TransportError as exc:
                raise _exc_fail(
                    "request_error",
                    "request_error",
                    exc,
                    policy.retry_on_transport_error and max_attempts > 1,
                ) from None
            except Exception as exc:
                raise _exc_fail("request_error", "request_error", exc, False) from None

            if not (200 <= resp.status_code < 300):
                raise _TransportFailure(
                    "http_error",
                    resp.status_code,
                    f"http_{resp.status_code}",
                    sanitize_error_body(resp.text, secrets=eff_secrets),
                    retryable=max_attempts > 1
                    and policy.is_status_retryable(resp.status_code),
                    raw_text=resp.text,
                )
            if protocol == "anthropic_messages" and max_attempts > 1:
                try:
                    probe = resp.json()
                except Exception:
                    probe = None
                if isinstance(probe, Mapping) and probe.get("type") == "error":
                    err_obj = probe.get("error")
                    if isinstance(err_obj, Mapping):
                        et = str(err_obj.get("type") or "error").strip()
                        em = str(err_obj.get("message") or "")
                        err_msg = f"{et}: {em}" if em else et
                    else:
                        et = "error"
                        err_msg = resp.text
                    raise _TransportFailure(
                        "http_error",
                        resp.status_code,
                        "anthropic_error",
                        sanitize_error_body(err_msg, secrets=eff_secrets),
                        retryable=et.lower()
                        in {"overloaded_error", "rate_limit_error", "api_error"},
                        raw_text=resp.text,
                    )
            return resp

        response: httpx.Response | None = None
        failure: _TransportFailure | None = None
        try:
            if max_attempts > 1:
                retrying = AsyncRetrying(
                    retry=retry_if_exception(
                        lambda e: isinstance(e, _TransportFailure) and e.retryable
                    ),
                    stop=stop_after_attempt(max_attempts),
                    wait=policy.wait
                    or wait_exponential_jitter(multiplier=0.2, max=10.0),
                    before_sleep=_log_retry,
                    reraise=True,
                )
                async for attempt in retrying:
                    with attempt:
                        response = await _attempt()
            else:
                response = await _attempt()
        except asyncio.CancelledError:
            raise
        except _TransportFailure as exc:
            failure = exc

        if failure is not None or response is None:
            assert failure is not None
            kind_lbl = (
                "HTTP error" if failure.status == "http_error" else "request failed"
            )
            logger.warning(
                "Model %s (scene=%s, status=%s, error=%s, model=%s, host=%s): %s",
                kind_lbl,
                scene,
                failure.http_status,
                failure.error_code,
                model,
                host,
                failure.error_body or "<empty>",
            )
            return await _finish(
                False,
                failure.status,
                http_status=failure.http_status,
                raw_text=failure.raw_text,
                error_code=failure.error_code,
                error_body=failure.error_body,
            )

        raw_text = response.text
        try:
            parsed = response.json()
        except Exception as exc:
            err_code, err_body = (
                "invalid_http_json",
                sanitize_error_body(
                    f"Invalid JSON ({exc}): {raw_text}", secrets=eff_secrets
                ),
            )
        else:
            if isinstance(parsed, Mapping):
                data = dict(parsed)
                if protocol == "anthropic_messages" and data.get("type") == "error":
                    err_obj = data.get("error")
                    if isinstance(err_obj, Mapping):
                        et = str(err_obj.get("type") or "error")
                        em = str(err_obj.get("message") or "")
                        err_msg = f"{et}: {em}" if em else et
                    else:
                        err_msg = raw_text
                    return await _finish(
                        False,
                        "http_error",
                        http_status=response.status_code,
                        data=data,
                        raw_text=raw_text,
                        error_code="anthropic_error",
                        error_body=sanitize_error_body(err_msg, secrets=eff_secrets),
                    )
                rm = data.get("model")
                actual = rm.strip() if isinstance(rm, str) and rm.strip() else model
                usage = (
                    usage_extractor(data)
                    if usage_extractor is not None
                    else parse_token_usage(data.get("usage"))
                )
                out_txt, reasoning, finish_reason = _extract_chat_output(
                    data, reasoning_key=reasoning_key, protocol=protocol
                )
                extracted_tc = _extract_chat_tool_calls(data, protocol=protocol)
                return await _finish(
                    True,
                    "ok",
                    http_status=response.status_code,
                    data=data,
                    raw_text=raw_text,
                    actual_model=actual,
                    usage=usage,
                    output_text=out_txt,
                    reasoning_content=reasoning,
                    finish_reason=finish_reason,
                    tool_calls=extracted_tc,
                )
            err_code = "non_object_http_json"
            err_body = f"Non-object JSON root: {type(parsed).__name__}"

        logger.warning(
            "Model %s (scene=%s, model=%s, host=%s): %s",
            err_code,
            scene,
            model,
            host,
            err_body,
        )
        return await _finish(
            False,
            "request_error",
            http_status=response.status_code,
            raw_text=raw_text,
            error_code=err_code,
            error_body=err_body,
        )


class OpenAIChatTransport:
    """Thin OpenAI Chat Completions transport built on ``ModelHttpTransport``."""

    def __init__(
        self,
        *,
        profile: OpenAICompatProfile,
        model: str,
        api_key: str = "",
        default_session: str = "spectra:default",
        transport: ModelHttpTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
        default_timeout_sec: float = 30.0,
    ) -> None:
        self._profile = profile
        self._model = model.strip()
        self._api_key = api_key.strip()
        self._default_session = default_session
        self._owns_transport = transport is None
        self._transport = transport or ModelHttpTransport(
            http_client=http_client, default_timeout_sec=default_timeout_sec
        )
        self._endpoint_url = (
            resolve_decision_endpoint(profile.base_url, protocol="openai_chat")
            if profile.base_url
            else ""
        )
        hdrs = dict(profile.default_headers)
        if self._api_key and "authorization" not in {k.lower() for k in hdrs}:
            hdrs["Authorization"] = f"Bearer {self._api_key}"
        if "content-type" not in {k.lower() for k in hdrs}:
            hdrs["Content-Type"] = "application/json"
        self._base_headers = hdrs

    @property
    def profile(self) -> OpenAICompatProfile:
        return self._profile

    @property
    def endpoint_url(self) -> str:
        return self._endpoint_url

    @property
    def transport(self) -> ModelHttpTransport:
        return self._transport

    async def aclose(self) -> None:
        if self._owns_transport:
            await self._transport.aclose()

    close = aclose

    def build_headers(self, *, session_key: str | None = None) -> dict[str, str]:
        headers = dict(self._base_headers)
        headers.update(
            self._profile.build_request_headers(
                session_key=session_key or _SESSION_KEY_VAR.get(),
                default_session=self._default_session,
            )
        )
        return headers

    def build_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        reasoning_effort: str = "",
        extra_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [dict(m) for m in messages],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = copy.deepcopy(dict(response_format))
        if effort := (reasoning_effort or "").strip():
            if self._profile.reasoning_key == "reasoning":
                payload["reasoning"] = {"effort": effort}
            else:
                payload["reasoning_effort"] = effort
        for src in (self._profile.extra_body, extra_body):
            for k, v in (src or {}).items():
                if k not in ("model", "messages"):
                    payload[k] = copy.deepcopy(v)
        return payload

    async def chat_completions(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        reasoning_effort: str = "",
        extra_body: Mapping[str, Any] | None = None,
        timeout_sec: float = 20.0,
        retry_policy: RetryPolicy | None = None,
        scene: str = "chat",
        role_label: str = "",
        session_key: str | None = None,
        usage_kind: str | None = None,
        usage_callback: UsageCallback | None = None,
        strip_response_format_on_400: bool = False,
    ) -> TransportResponse:
        return await self._transport.post_json(
            self._endpoint_url,
            self.build_payload(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
                extra_body=extra_body,
            ),
            self.build_headers(session_key=session_key),
            timeout_sec=timeout_sec,
            retry_policy=retry_policy,
            scene=scene,
            role_label=role_label or scene,
            protocol="openai_chat",
            model=self._model,
            usage_kind=usage_kind,
            usage_callback=usage_callback,
            strip_response_format_on_400=strip_response_format_on_400,
            secrets=(self._api_key,) if self._api_key else (),
            reasoning_key=self._profile.reasoning_key,
        )
