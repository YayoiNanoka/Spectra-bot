"""Generic, domain-agnostic in-memory cosine similarity index backed by NumPy.

Maintains a contiguous L2-normalized ``float32`` matrix indexed by integer row
IDs together with ``model_tag`` and a monotonic ``version`` counter. Contains
no business-domain filtering logic: callers restrict candidates via
``allowed_ids`` or a boolean ``mask`` aligned with :attr:`VectorIndex.ids`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

VectorInput = bytes | bytearray | memoryview | Sequence[float] | np.ndarray
VectorLoader = Callable[[], Awaitable[Sequence[tuple[int, VectorInput]]]]

_MIN_VECTOR_NORM = 1e-12
_FLOAT32_BYTES = 4
_DEFAULT_OFFLOAD_THRESHOLD = 4096


def _coerce_unit_float32(raw: VectorInput) -> np.ndarray | None:
    """Convert raw bytes/sequence/ndarray to a finite unit-normalized float32 1D array.

    Returns ``None`` when the input is empty, has invalid byte length, contains
    non-finite values, or has near-zero norm.
    """
    arr: np.ndarray
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = raw.tobytes() if isinstance(raw, memoryview) else raw
        if len(buf) == 0 or len(buf) % _FLOAT32_BYTES != 0:
            return None
        arr = np.frombuffer(buf, dtype="<f4").astype(np.float32, copy=True)
    elif isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.size == 0:
            return None
        arr = np.asarray(raw, dtype=np.float32)
    else:
        if isinstance(raw, str):
            return None
        try:
            arr = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if arr.ndim != 1 or arr.size == 0:
            return None

    if not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= _MIN_VECTOR_NORM:
        return None
    if abs(norm - 1.0) > 1e-5:
        arr = (arr / np.float32(norm)).astype(np.float32, copy=False)
        if not np.all(np.isfinite(arr)):
            return None
    return arr


def _freeze_snapshot(
    ids: np.ndarray,
    matrix: np.ndarray,
    id_to_pos: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    ids.setflags(write=False)
    matrix.setflags(write=False)
    return ids, matrix, id_to_pos


def _empty_snapshot() -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    return _freeze_snapshot(
        np.empty(0, dtype=np.int64),
        np.empty((0, 0), dtype=np.float32),
        {},
    )


class VectorIndex:
    """Lazy-rebuilding ``float32`` unit-vector matrix index.

    Tracks ``(ids, matrix, model_tag, version)``. Writers call
    :meth:`invalidate` (or incremental :meth:`upsert` / :meth:`remove`);
    readers call :meth:`search` (or :meth:`ensure_fresh` + :meth:`search_sync`)
    which lazily rebuilds when ``version`` has advanced past ``built_version``
    or when ``model_tag`` changes.

    Args:
        loader: Optional default async loader returning ``(id, vector)`` pairs.
        offload_threshold: Minimum matrix row count at which :meth:`search`
            offloads the NumPy matmul to :func:`asyncio.to_thread` so the event
            loop stays responsive. Below this threshold the matmul runs inline
            (typically sub-millisecond).
    """

    def __init__(
        self,
        *,
        loader: VectorLoader | None = None,
        offload_threshold: int = _DEFAULT_OFFLOAD_THRESHOLD,
    ) -> None:
        self._loader = loader
        self._offload_threshold = max(1, int(offload_threshold))
        self._ids, self._matrix, self._id_to_pos = _empty_snapshot()
        self._model_tag: str | None = None
        self._version: int = 0
        self._built_version: int = -1
        self._invalid_ids: set[int] = set()
        self._rebuild_lock = asyncio.Lock()

    @property
    def ids(self) -> tuple[int, ...]:
        """Return indexed integer IDs aligned with :attr:`matrix` rows."""
        return tuple(int(x) for x in self._ids.tolist())

    @property
    def matrix(self) -> np.ndarray:
        """Return the ``(N, D)`` unit-normalized ``float32`` matrix (read-only view)."""
        return self._matrix

    @property
    def model_tag(self) -> str | None:
        """Return the embedding model tag associated with the built matrix."""
        return self._model_tag

    @property
    def version(self) -> int:
        """Return the monotonic logical version (incremented on :meth:`invalidate`)."""
        return self._version

    @property
    def built_version(self) -> int:
        """Return the version at which the matrix was last built (``-1`` if never)."""
        return self._built_version

    @property
    def is_dirty(self) -> bool:
        """Return ``True`` when the matrix has never been built or was invalidated."""
        return self._built_version != self._version

    @property
    def dimension(self) -> int:
        """Return the vector dimension ``D`` (``0`` when empty)."""
        if self._matrix.ndim != 2 or self._matrix.shape[0] == 0:
            return 0
        return int(self._matrix.shape[1])

    @property
    def invalid_ids(self) -> frozenset[int]:
        """Return IDs skipped during the last rebuild due to invalid vector data."""
        return frozenset(self._invalid_ids)

    def __len__(self) -> int:
        return int(self._ids.size)

    def __contains__(self, item_id: object) -> bool:
        if isinstance(item_id, bool) or not isinstance(item_id, int):
            return False
        return item_id in self._id_to_pos

    def invalidate(self) -> int:
        """Mark the index stale by incrementing :attr:`version`.

        Returns:
            The new :attr:`version` value.
        """
        self._version += 1
        return self._version

    def clear(self, *, model_tag: str | None = None) -> None:
        """Reset the matrix to empty and mark it clean at the current version."""
        self._ids, self._matrix, self._id_to_pos = _empty_snapshot()
        self._model_tag = model_tag
        self._invalid_ids = set()
        self._built_version = self._version

    def rebuild(
        self,
        entries: Sequence[tuple[int, VectorInput]],
        *,
        model_tag: str | None = None,
        built_version: int | None = None,
    ) -> int:
        """Replace the matrix from ``(id, vector)`` pairs.

        Invalid, non-finite, zero-norm, or dimension-mismatched vectors are
        skipped and recorded in :attr:`invalid_ids`. Duplicate IDs keep the
        last valid vector.

        Returns:
            Number of indexed vectors.
        """
        deduped: dict[int, np.ndarray] = {}
        invalid: set[int] = set()
        expected_dim: int | None = None

        for raw_id, raw_vec in entries:
            item_id = int(raw_id)
            vec = _coerce_unit_float32(raw_vec)
            if vec is None:
                invalid.add(item_id)
                deduped.pop(item_id, None)
                continue
            if expected_dim is None:
                expected_dim = int(vec.shape[0])
            elif int(vec.shape[0]) != expected_dim:
                logger.warning(
                    "VectorIndex skipping id=%d with mismatched dim=%d (expected %d).",
                    item_id,
                    vec.shape[0],
                    expected_dim,
                )
                invalid.add(item_id)
                deduped.pop(item_id, None)
                continue
            invalid.discard(item_id)
            deduped[item_id] = vec

        if not deduped or expected_dim is None:
            new_ids, new_matrix, new_map = _empty_snapshot()
        else:
            ids_arr = np.fromiter(deduped.keys(), dtype=np.int64, count=len(deduped))
            matrix = np.vstack(list(deduped.values())).astype(np.float32, copy=True)
            id_map = {int(item_id): pos for pos, item_id in enumerate(ids_arr.tolist())}
            new_ids, new_matrix, new_map = _freeze_snapshot(ids_arr, matrix, id_map)

        self._ids, self._matrix, self._id_to_pos = new_ids, new_matrix, new_map

        self._model_tag = model_tag
        self._invalid_ids = invalid
        self._built_version = (
            self._version if built_version is None else int(built_version)
        )
        return int(self._ids.size)

    def upsert(
        self,
        item_id: int,
        vector: VectorInput,
        *,
        model_tag: str | None = None,
    ) -> bool:
        """Incrementally insert or update a single row when the index is clean.

        Returns ``True`` if updated in place, or ``False`` if the index was
        dirty, had a mismatched ``model_tag``/dimension, or ``vector`` was
        invalid (in which case the index is marked dirty via
        :meth:`invalidate` when appropriate).
        """
        if self.is_dirty:
            return False
        if (
            model_tag is not None
            and self._model_tag is not None
            and (model_tag != self._model_tag)
        ):
            self.invalidate()
            return False

        vec = _coerce_unit_float32(vector)
        if vec is None:
            self._invalid_ids.add(int(item_id))
            self.remove(int(item_id))
            return False

        dim = int(vec.shape[0])
        if self._ids.size > 0 and self.dimension != dim:
            self.invalidate()
            return False

        iid = int(item_id)
        if self._model_tag is None and model_tag is not None:
            self._model_tag = model_tag

        # Copy-on-Write: build fresh read-only arrays & mapping so concurrent
        # worker-thread searches never observe torn state or mutate shared buffers.
        pos = self._id_to_pos.get(iid)
        if pos is not None:
            new_ids = self._ids.copy()
            new_matrix = self._matrix.copy()
            new_matrix[pos] = vec
            new_map = dict(self._id_to_pos)
        elif self._ids.size == 0:
            new_ids = np.array([iid], dtype=np.int64)
            new_matrix = vec.reshape(1, dim).copy()
            new_map = {iid: 0}
        else:
            new_pos = int(self._ids.size)
            new_ids = np.append(self._ids, np.int64(iid))
            new_matrix = np.vstack([self._matrix, vec.reshape(1, dim)])
            new_map = dict(self._id_to_pos)
            new_map[iid] = new_pos

        self._ids, self._matrix, self._id_to_pos = _freeze_snapshot(
            new_ids, new_matrix, new_map
        )
        self._invalid_ids.discard(iid)
        self._version += 1
        self._built_version = self._version
        return True

    def remove(self, item_id: int) -> bool:
        """Remove ``item_id`` via CoW snapshot if present and clean, else ``False``."""
        if self.is_dirty:
            return False
        iid = int(item_id)
        self._invalid_ids.discard(iid)
        pos = self._id_to_pos.get(iid)
        if pos is None:
            return False

        last_pos = int(self._ids.size) - 1
        if last_pos == 0:
            new_ids, new_matrix, new_map = _empty_snapshot()
        else:
            new_ids = self._ids[:last_pos].copy()
            new_matrix = self._matrix[:last_pos].copy()
            new_map = dict(self._id_to_pos)
            del new_map[iid]
            if pos != last_pos:
                moved_id = int(self._ids[last_pos])
                new_ids[pos] = moved_id
                new_matrix[pos] = self._matrix[last_pos]
                new_map[moved_id] = pos
            new_ids, new_matrix, new_map = _freeze_snapshot(
                new_ids, new_matrix, new_map
            )

        self._ids, self._matrix, self._id_to_pos = new_ids, new_matrix, new_map
        self._version += 1
        self._built_version = self._version
        return True

    async def ensure_fresh(
        self,
        loader: VectorLoader | None = None,
        *,
        model_tag: str | None = None,
    ) -> bool:
        """Lazily rebuild the index if dirty or if ``model_tag`` differs.

        Coalesces concurrent callers via an internal ``asyncio.Lock`` and
        snapshots :attr:`version` before awaiting ``loader`` so concurrent
        invalidations during loading keep the index marked dirty.

        Returns:
            ``True`` if a rebuild was executed, ``False`` if already fresh.
        """
        needs_rebuild = self.is_dirty or (
            model_tag is not None and self._model_tag != model_tag
        )
        if not needs_rebuild:
            return False

        resolved_loader = loader or self._loader
        if resolved_loader is None:
            return False

        async with self._rebuild_lock:
            needs_rebuild = self.is_dirty or (
                model_tag is not None and self._model_tag != model_tag
            )
            if not needs_rebuild:
                return False
            snapshot_version = self._version
            entries = await resolved_loader()
            self.rebuild(entries, model_tag=model_tag, built_version=snapshot_version)
            return True

    @staticmethod
    def _compute_scores(
        ids: np.ndarray,
        matrix: np.ndarray,
        id_to_pos: dict[int, int],
        query: np.ndarray,
        *,
        top_k: int,
        min_score: float,
        allowed_ids: Collection[int] | None,
        mask: np.ndarray | None,
    ) -> list[tuple[int, float]]:
        n_rows = int(ids.size)
        if n_rows == 0 or top_k <= 0 or matrix.shape[1] != query.shape[0]:
            return []

        if mask is not None and allowed_ids is not None:
            raise ValueError("Specify at most one of 'allowed_ids' or 'mask'.")

        if mask is not None:
            if mask.shape != (n_rows,):
                raise ValueError(
                    f"mask shape {mask.shape} does not match index size ({n_rows},)."
                )
            selected_positions = np.flatnonzero(mask)
            if selected_positions.size == 0:
                return []
            sub_matrix = matrix[selected_positions]
            sub_ids = ids[selected_positions]
        elif allowed_ids is not None:
            if not allowed_ids:
                return []
            allowed_set = (
                allowed_ids
                if isinstance(allowed_ids, (set, frozenset))
                else set(allowed_ids)
            )
            if len(allowed_set) == n_rows and all(i in id_to_pos for i in allowed_set):
                sub_matrix = matrix
                sub_ids = ids
            else:
                positions = [id_to_pos[iid] for iid in allowed_set if iid in id_to_pos]
                if not positions:
                    return []
                pos_arr = np.asarray(positions, dtype=np.intp)
                sub_matrix = matrix[pos_arr]
                sub_ids = ids[pos_arr]
        else:
            sub_matrix = matrix
            sub_ids = ids

        scores = sub_matrix @ query
        np.clip(scores, -1.0, 1.0, out=scores)

        keep = np.flatnonzero(scores >= min_score)
        if keep.size == 0:
            return []

        kept_scores = scores[keep]
        kept_ids = sub_ids[keep]

        if kept_scores.size > top_k:
            part = np.argpartition(kept_scores, -top_k)[-top_k:]
            kept_scores = kept_scores[part]
            kept_ids = kept_ids[part]

        pairs = [
            (int(iid), float(score))
            for iid, score in zip(kept_ids.tolist(), kept_scores.tolist(), strict=True)
        ]
        pairs.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
        return pairs

    def search_sync(
        self,
        query_vector: VectorInput,
        *,
        top_k: int = 10,
        min_score: float = -1.0,
        allowed_ids: Collection[int] | None = None,
        mask: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Run synchronous cosine top-k search against the currently built matrix."""
        if top_k <= 0 or self._ids.size == 0:
            return []
        q = _coerce_unit_float32(query_vector)
        if q is None:
            return []
        return self._compute_scores(
            self._ids,
            self._matrix,
            self._id_to_pos,
            q,
            top_k=int(top_k),
            min_score=float(min_score),
            allowed_ids=allowed_ids,
            mask=mask,
        )

    async def search(
        self,
        query_vector: VectorInput,
        *,
        top_k: int = 10,
        min_score: float = -1.0,
        allowed_ids: Collection[int] | None = None,
        mask: np.ndarray | None = None,
        loader: VectorLoader | None = None,
        model_tag: str | None = None,
    ) -> list[tuple[int, float]]:
        """Lazily refresh if needed and run cosine top-k search.

        Offloads the matrix multiplication to a worker thread when the matrix
        row count meets or exceeds ``offload_threshold``; smaller matrices run
        inline to avoid thread-dispatch overhead.
        """
        if top_k <= 0:
            return []
        await self.ensure_fresh(loader, model_tag=model_tag)
        ids = self._ids
        matrix = self._matrix
        id_to_pos = self._id_to_pos
        if ids.size == 0:
            return []
        q = _coerce_unit_float32(query_vector)
        if q is None:
            return []

        kwargs: dict[str, Any] = {
            "top_k": int(top_k),
            "min_score": float(min_score),
            "allowed_ids": allowed_ids,
            "mask": mask,
        }
        if ids.size >= self._offload_threshold:
            return await asyncio.to_thread(
                self._compute_scores,
                ids,
                matrix,
                id_to_pos,
                q,
                **kwargs,
            )
        return self._compute_scores(ids, matrix, id_to_pos, q, **kwargs)
