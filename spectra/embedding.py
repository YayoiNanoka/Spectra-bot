"""Pure-stdlib float32 vector codec and async OpenAI-compatible embedding client.

Provides compact L2-normalized little-endian ``float32`` serialization, cosine
similarity helpers, and :class:`EmbeddingClient` with batching, retry/jitter,
API-key redaction, and safe degradation on transient or schema failures.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import logging
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import httpx
from tenacity import wait_exponential_jitter
from tenacity.wait import wait_base

from spectra.config import EmbeddingConfig
from spectra.model_transport import (
    ModelHttpTransport,
    RetryPolicy,
    TokenUsage,
    parse_token_usage,
)
from spectra.providers import (
    EmbeddingEndpointProfile,
    resolve_embedding_profile,
    should_send_embedding_dimensions,
    should_send_embedding_text_type,
)
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)

_FLOAT32_BYTES = 4
_MIN_VECTOR_NORM = 1e-12
DEFAULT_EMBEDDING_DIMENSIONS = 512

EmbeddingTextType = Literal["document", "query"]
_VALID_TEXT_TYPES: frozenset[str] = frozenset({"document", "query"})


def _extract_embedding_usage(data: Mapping[str, Any]) -> TokenUsage:
    raw_usage = data.get("usage")
    parsed = parse_token_usage(raw_usage)
    if parsed.input_tokens > 0 or not isinstance(raw_usage, Mapping):
        return parsed
    total = raw_usage.get("total_tokens")
    if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
        return TokenUsage(input_tokens=total, total_tokens=total)
    return parsed


@functools.lru_cache(maxsize=64)
def _float32_struct(dimension: int) -> struct.Struct:
    return struct.Struct(f"<{dimension}f")


def format_embedding_model_tag(
    model: str,
    dimension: int,
    *,
    asymmetric: bool = False,
) -> str:
    """Format a canonical ``<model>:<dimension>[:asym]`` tag for persisted embeddings.

    Args:
        model: Non-empty embedding model identifier.
        dimension: Positive integer vector dimension.
        asymmetric: When ``True``, appends ``:asym`` to distinguish asymmetric
            ``text_type`` embeddings from legacy symmetric vectors.

    Returns:
        Canonical model tag string.

    Raises:
        ValueError: If ``model`` is blank or ``dimension`` is not a positive int.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Embedding model name must be a non-empty string.")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError(
            f"Embedding dimension must be an integer >= 1, got {dimension!r}."
        )
    base = f"{model.strip()}:{dimension}"
    return f"{base}:asym" if asymmetric else base


def pack_normalized_vector(values: Sequence[float]) -> tuple[bytes, int]:
    """L2-normalize a real vector and pack it as little-endian ``float32`` bytes.

    Args:
        values: Non-empty sequence of finite real numbers.

    Returns:
        Tuple of ``(blob, dimension)`` where ``blob`` has length ``4 * dimension``.

    Raises:
        TypeError: If ``values`` is not a numeric sequence.
        ValueError: If ``values`` is empty, contains booleans/non-numbers/non-finite
            values, has near-zero norm, or overflows ``float32``.
    """
    if isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(
        values, Sequence
    ):
        raise TypeError(
            f"Embedding vector must be a sequence of numbers, "
            f"got {type(values).__name__}."
        )
    dim = len(values)
    if dim == 0:
        raise ValueError("Embedding vector must not be empty.")

    floats: list[float] = []
    for idx, raw in enumerate(values):
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ValueError(
                f"Embedding vector element at index {idx} must be a real number, "
                f"got {type(raw).__name__}."
            )
        fval = float(raw)
        if not math.isfinite(fval):
            raise ValueError(f"Embedding vector element at index {idx} must be finite.")
        floats.append(fval)

    norm = math.hypot(*floats)
    if not math.isfinite(norm) or norm <= _MIN_VECTOR_NORM:
        raise ValueError(
            f"Embedding vector norm is invalid or too close to zero: {norm!r}."
        )

    normalized = [v / norm for v in floats]
    packer = _float32_struct(dim)
    try:
        blob = packer.pack(*normalized)
    except OverflowError as exc:
        raise ValueError("Embedding vector overflowed float32 packing.") from exc

    unpacked = packer.unpack(blob)
    if not all(math.isfinite(v) for v in unpacked):
        raise ValueError("Packed float32 embedding vector contains non-finite values.")
    return blob, dim


def unpack_vector(blob: bytes | bytearray | memoryview) -> tuple[float, ...]:
    """Unpack a little-endian ``float32`` byte blob into a tuple of floats.

    Args:
        blob: Non-empty bytes-like object with byte length divisible by 4.

    Returns:
        Tuple of unpacked finite floats.

    Raises:
        TypeError: If ``blob`` is not bytes-like.
        ValueError: If byte length is zero, not a multiple of 4, or contains
            non-finite float32 values.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"Vector blob must be bytes-like, got {type(blob).__name__}.")
    raw = blob.tobytes() if isinstance(blob, memoryview) else blob
    byte_len = len(raw)
    if byte_len == 0 or byte_len % _FLOAT32_BYTES != 0:
        raise ValueError(
            f"Vector blob byte length must be a positive multiple of 4, got {byte_len}."
        )
    dim = byte_len // _FLOAT32_BYTES
    values = _float32_struct(dim).unpack(raw)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Vector blob contains non-finite float32 values.")
    return values


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length L2-normalized vectors.

    Computes the inner product via :func:`math.sumprod` and clamps the result
    into ``[-1.0, 1.0]`` to absorb minor ``float32`` rounding drift.

    Args:
        vec_a: First normalized float sequence.
        vec_b: Second normalized float sequence of the same length.

    Returns:
        Clamped similarity score in ``[-1.0, 1.0]``.

    Raises:
        TypeError: If either input is not a sequence.
        ValueError: If lengths are zero or mismatched, elements are invalid or
            non-finite, or the dot product is non-finite.
    """
    if (
        isinstance(vec_a, (str, bytes, bytearray, memoryview))
        or isinstance(vec_b, (str, bytes, bytearray, memoryview))
        or not isinstance(vec_a, Sequence)
        or not isinstance(vec_b, Sequence)
    ):
        raise TypeError("Vectors must be sequences of real numbers.")
    if not vec_a or len(vec_a) != len(vec_b):
        raise ValueError(
            "Vectors must have equal non-zero lengths, "
            f"got {len(vec_a)} and {len(vec_b)}."
        )

    for idx, (a, b) in enumerate(zip(vec_a, vec_b, strict=True)):
        if type(a) is not float and (
            isinstance(a, bool) or not isinstance(a, int | float)
        ):
            raise ValueError(
                f"Vector element at index {idx} must be a real number, "
                f"got {type(a).__name__}."
            )
        if type(b) is not float and (
            isinstance(b, bool) or not isinstance(b, int | float)
        ):
            raise ValueError(
                f"Vector element at index {idx} must be a real number, "
                f"got {type(b).__name__}."
            )
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"Vector elements at index {idx} must be finite.")

    dot = float(math.sumprod(vec_a, vec_b))
    if not math.isfinite(dot):
        raise ValueError("Cosine similarity result is not finite.")
    return max(-1.0, min(1.0, dot))


@dataclass(slots=True, frozen=True)
class EmbeddingResult:
    """Normalized float32 embedding blob and metadata for a single input text."""

    blob: bytes
    dimension: int
    model_tag: str


class _NonRetryableEmbeddingError(Exception):
    """Internal fail-fast error carrying an already-redacted message."""


class EmbeddingClient:
    """Async OpenAI-compatible text embedding client with batching and retries.

    Args:
        config: Dedicated :class:`spectra.config.EmbeddingConfig` instance.
        http_client: Optional externally managed :class:`httpx.AsyncClient`.
            When omitted, an owned client is created lazily and closed by
            :meth:`close`.
        retry_wait: Optional tenacity wait strategy override (useful in tests).
    """

    def __init__(
        self,
        config: EmbeddingConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        retry_wait: wait_base | None = None,
        usage_callback: UsageCallback | None = None,
    ) -> None:
        self._config = config
        self._closed = False
        self._usage_callback = usage_callback
        self._profile: EmbeddingEndpointProfile = resolve_embedding_profile(config)
        self._endpoint = self._profile.endpoint_url
        self._api_key = config.api_key.strip()
        self._retry_wait = retry_wait or wait_exponential_jitter(
            multiplier=0.2,
            max=10.0,
        )
        self._transport = ModelHttpTransport(
            http_client=http_client,
            default_timeout_sec=config.timeout_sec,
        )

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        """Attach or replace the model usage telemetry callback."""
        self._usage_callback = callback

    @property
    def _http_client(self) -> httpx.AsyncClient | None:
        return self._transport.http_client

    @property
    def profile(self) -> EmbeddingEndpointProfile:
        """Return the resolved :class:`EmbeddingEndpointProfile`."""
        return self._profile

    @property
    def endpoint(self) -> str:
        """Return the resolved embedding POST endpoint URL."""
        return self._endpoint

    @property
    def supports_text_type(self) -> bool:
        """Return whether this client sends ``text_type`` for asymmetric calls."""
        return should_send_embedding_text_type(
            self._profile.model,
            self._config.text_type_mode,
        )

    def resolve_target_model_tag(
        self,
        *,
        asymmetric: bool = False,
        dimensions: int | None = None,
    ) -> str | None:
        """Derive the canonical model tag when the output dimension is known.

        Returns ``None`` when the client is unconfigured or the effective
        target dimension cannot be inferred statically (e.g. ``dimensions=None``
        or ``dimensions_mode="never"``).
        """
        if not self._config.is_configured or not self._profile.model:
            return None
        target_dim = self._config.dimensions if dimensions is None else dimensions
        if target_dim is None or not should_send_embedding_dimensions(
            self._profile.model,
            self._config.dimensions_mode,
        ):
            return None
        use_asym = bool(asymmetric and self.supports_text_type)
        return format_embedding_model_tag(
            self._profile.model,
            target_dim,
            asymmetric=use_asym,
        )

    def _redact(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            return text.replace(self._api_key, "[REDACTED]")
        return text

    def _get_http_client(self) -> httpx.AsyncClient:
        return self._transport.get_http_client()

    async def close(self) -> None:
        """Close the owned HTTP client idempotently."""
        self._closed = True
        await self._transport.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    def _build_batch_payload(
        self,
        batch_texts: Sequence[str],
        *,
        text_type: EmbeddingTextType | None = None,
        dimensions: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        payload: dict[str, Any] = copy.deepcopy(self._profile.extra_body)
        payload["model"] = self._profile.model
        payload["input"] = list(batch_texts)
        target_dim = self._config.dimensions if dimensions is None else dimensions
        if target_dim is not None and should_send_embedding_dimensions(
            self._profile.model,
            self._config.dimensions_mode,
        ):
            payload["dimensions"] = target_dim
        sent_text_type = False
        if text_type is not None:
            if text_type not in _VALID_TEXT_TYPES:
                raise ValueError(
                    "text_type must be 'document', 'query', or None, "
                    f"got {text_type!r}."
                )
            if self.supports_text_type:
                payload["text_type"] = text_type
                sent_text_type = True
        return payload, sent_text_type

    def _parse_batch_response(
        self,
        data: Any,
        expected_count: int,
        *,
        asymmetric: bool = False,
    ) -> list[EmbeddingResult]:
        if not isinstance(data, Mapping):
            raise _NonRetryableEmbeddingError(
                "Embedding response root is not a JSON object."
            )
        raw_items = data.get("data")
        if not isinstance(raw_items, list) or len(raw_items) != expected_count:
            got = len(raw_items) if isinstance(raw_items, list) else type(raw_items)
            raise _NonRetryableEmbeddingError(
                f"Embedding response 'data' must be a list of length "
                f"{expected_count}, got {got!r}."
            )

        ordered: list[tuple[bytes, int] | None] = [None] * expected_count
        for entry in raw_items:
            if not isinstance(entry, Mapping):
                raise _NonRetryableEmbeddingError(
                    "Embedding response entry is not a JSON object."
                )
            idx = entry.get("index")
            if (
                isinstance(idx, bool)
                or not isinstance(idx, int)
                or idx < 0
                or idx >= expected_count
            ):
                raise _NonRetryableEmbeddingError(
                    f"Embedding response entry has invalid index {idx!r}."
                )
            if ordered[idx] is not None:
                raise _NonRetryableEmbeddingError(
                    f"Embedding response contains duplicate index {idx}."
                )
            raw_embedding = entry.get("embedding")
            try:
                blob, dim = pack_normalized_vector(raw_embedding)
            except (TypeError, ValueError) as exc:
                raise _NonRetryableEmbeddingError(
                    f"Invalid embedding vector at index {idx}: {self._redact(str(exc))}"
                ) from None
            ordered[idx] = (blob, dim)

        if any(item is None for item in ordered):
            raise _NonRetryableEmbeddingError(
                "Embedding response did not cover all expected batch indices."
            )

        packed = [item for item in ordered if item is not None]
        expected_dim = packed[0][1]
        for idx, (_, dim) in enumerate(packed):
            if dim != expected_dim:
                raise _NonRetryableEmbeddingError(
                    f"Inconsistent embedding dimensions in batch: index 0 has "
                    f"{expected_dim}, index {idx} has {dim}."
                )

        model_tag = format_embedding_model_tag(
            self._profile.model,
            expected_dim,
            asymmetric=asymmetric,
        )
        return [
            EmbeddingResult(blob=blob, dimension=dim, model_tag=model_tag)
            for blob, dim in packed
        ]

    async def _embed_batch(
        self,
        batch_texts: Sequence[str],
        *,
        scene: str = "embedding",
        text_type: EmbeddingTextType | None = None,
        dimensions: int | None = None,
    ) -> list[EmbeddingResult]:
        resolved_scene = (scene or "").strip() or "embedding"
        headers = dict(self._profile.headers)
        if "content-type" not in {k.lower() for k in headers}:
            headers["Content-Type"] = "application/json"

        payload, sent_text_type = self._build_batch_payload(
            batch_texts,
            text_type=text_type,
            dimensions=dimensions,
        )
        resp = await self._transport.post_json(
            self._endpoint,
            payload,
            headers,
            timeout_sec=self._config.timeout_sec,
            retry_policy=RetryPolicy(
                max_retries=self._config.max_retries,
                wait=self._retry_wait,
            ),
            scene=resolved_scene,
            role_label="embedding",
            protocol="openai_embeddings",
            model=self._profile.model,
            usage_extractor=_extract_embedding_usage,
            secrets=(self._api_key,) if self._api_key else (),
        )
        if not resp.ok or resp.data is None:
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="embedding",
                    scene=resolved_scene,
                    model=self._profile.model,
                    ok=False,
                    latency_ms=resp.latency_ms,
                ),
            )
            detail = resp.error_body or resp.error_code or "embedding_request_failed"
            raise _NonRetryableEmbeddingError(self._redact(detail))

        try:
            parsed = self._parse_batch_response(
                resp.data,
                len(batch_texts),
                asymmetric=sent_text_type,
            )
        except Exception:
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="embedding",
                    scene=resolved_scene,
                    model=self._profile.model,
                    ok=False,
                    latency_ms=resp.latency_ms,
                ),
            )
            raise

        await emit_usage(
            self._usage_callback,
            UsageRecord(
                kind="embedding",
                scene=resolved_scene,
                model=resp.model or self._profile.model,
                ok=True,
                input_tokens=resp.usage.input_tokens,
                latency_ms=resp.latency_ms,
            ),
        )
        return parsed

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        scene: str = "embedding",
        text_type: EmbeddingTextType | None = None,
        dimensions: int | None = None,
    ) -> list[EmbeddingResult | None]:
        """Embed a sequence of texts, preserving 1:1 input indices.

        Blank or whitespace-only inputs map directly to ``None`` without issuing
        HTTP calls. Non-blank inputs are sliced by ``config.batch_size``; any
        batch failure logs a redacted warning and leaves ``None`` at that
        batch's positions without failing other batches. ``asyncio.CancelledError``
        always propagates.

        Args:
            texts: Sequence of input text strings.
            scene: Optional business scene identifier for usage accounting.

        Returns:
            List of :class:`EmbeddingResult` or ``None`` aligned 1:1 with ``texts``.
        """
        if text_type is not None and text_type not in _VALID_TEXT_TYPES:
            raise ValueError(
                f"text_type must be 'document', 'query', or None, got {text_type!r}."
            )
        if dimensions is not None and (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions < 1
        ):
            raise ValueError(
                f"dimensions must be an integer >= 1 or None, got {dimensions!r}."
            )
        if not texts:
            return []

        results: list[EmbeddingResult | None] = [None] * len(texts)
        non_blank: list[tuple[int, str]] = [
            (idx, text)
            for idx, text in enumerate(texts)
            if isinstance(text, str) and text.strip()
        ]
        if not non_blank:
            return results

        if self._closed:
            logger.warning(
                "EmbeddingClient.embed_texts called after close(); skipping."
            )
            return results

        if not self._config.is_configured or not self._endpoint:
            logger.warning("EmbeddingClient is not configured; returning None results.")
            return results

        batch_size = self._config.batch_size
        for start in range(0, len(non_blank), batch_size):
            chunk = non_blank[start : start + batch_size]
            chunk_texts = [text for _, text in chunk]
            try:
                batch_results = await self._embed_batch(
                    chunk_texts,
                    scene=scene,
                    text_type=text_type,
                    dimensions=dimensions,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Embedding batch (%d item(s)) failed for model %r: %s",
                    len(chunk_texts),
                    self._profile.model,
                    self._redact(str(exc)),
                )
                continue

            for (orig_idx, _), emb in zip(chunk, batch_results, strict=True):
                results[orig_idx] = emb

        return results

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "embedding",
        text_type: EmbeddingTextType | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResult | None:
        """Embed a single text string, returning ``None`` on blank input or error."""
        return (
            await self.embed_texts(
                [text],
                scene=scene,
                text_type=text_type,
                dimensions=dimensions,
            )
        )[0]
