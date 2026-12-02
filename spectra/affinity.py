"""Pure behavioral affinity tiering, clamping, and snapshot resolution.

Affinity scores strictly govern behavioral parameters (reply gating, poke
reverse probability, proactive check-in cadence) and are NEVER injected into
LLM system prompts or rendered user profile text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from spectra.config import AccessConfig, AffinityConfig
    from spectra.memory import MemoryStore

AffinityTier = Literal["estranged", "stranger", "familiar", "close", "trusted"]

AFFINITY_TIER_ORDER: tuple[AffinityTier, ...] = (
    "estranged",
    "stranger",
    "familiar",
    "close",
    "trusted",
)

AFFINITY_TIER_LABELS: dict[AffinityTier, str] = {
    "estranged": "疏离",
    "stranger": "路人",
    "familiar": "熟络",
    "close": "亲近",
    "trusted": "信赖",
}

AFFINITY_TIER_MIN_SCORES: dict[AffinityTier, int] = {
    "estranged": 0,
    "stranger": 15,
    "familiar": 30,
    "close": 60,
    "trusted": 100,
}


def score_to_tier(score: int) -> AffinityTier:
    """Map an integer affinity score to its behavioral tier.

    Ranges:
    - ``[0, 15)`` -> ``"estranged"`` (疏离)
    - ``[15, 30)`` -> ``"stranger"`` (路人)
    - ``[30, 60)`` -> ``"familiar"`` (熟络)
    - ``[60, 100)`` -> ``"close"`` (亲近)
    - ``[100, 120]`` -> ``"trusted"`` (信赖)
    """
    val = int(score)
    if val < 15:
        return "estranged"
    if val < 30:
        return "stranger"
    if val < 60:
        return "familiar"
    if val < 100:
        return "close"
    return "trusted"


def tier_label(tier: AffinityTier) -> str:
    """Return the Chinese display label for an affinity tier."""
    return AFFINITY_TIER_LABELS[tier]


def tier_min_score(tier: str) -> int | None:
    """Return the minimum score required for ``tier``, or ``None`` if invalid."""
    key = str(tier or "").strip().lower()
    if key in AFFINITY_TIER_MIN_SCORES:
        return AFFINITY_TIER_MIN_SCORES[key]  # type: ignore[index]
    return None


def clamp_score(score: int, min_score: int = 0, max_score: int = 120) -> int:
    """Clamp an affinity score into ``[min_score, max_score]``."""
    lo = int(min_score)
    hi = max(lo, int(max_score))
    val = int(score)
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def clamp_delta(delta: int, max_delta: int = 3) -> int:
    """Clamp a single-pass affinity delta into ``[-max_delta, +max_delta]``."""
    limit = max(0, int(max_delta))
    val = int(delta)
    if val < -limit:
        return -limit
    if val > limit:
        return limit
    return val


def parse_affinity_delta(raw: Any, *, max_delta: int = 3) -> int:
    """Safely parse an LLM-produced ``affinity_delta`` and clamp it."""
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return clamp_delta(raw, max_delta)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return 0
        try:
            return clamp_delta(int(text), max_delta)
        except ValueError:
            return 0
    return 0


@dataclass(slots=True, frozen=True)
class AffinitySnapshot:
    """Resolved behavioral affinity snapshot for a user."""

    user_id: str
    score: int
    tier: AffinityTier
    tier_label: str
    locked: bool
    updated_at: float | None = None


def make_affinity_snapshot(
    user_id: str,
    score: int,
    *,
    locked: bool = False,
    updated_at: float | None = None,
    min_score: int = 0,
    max_score: int = 120,
) -> AffinitySnapshot:
    """Build an :class:`AffinitySnapshot` with clamped score and derived tier."""
    clamped = clamp_score(score, min_score=min_score, max_score=max_score)
    tier = score_to_tier(clamped)
    return AffinitySnapshot(
        user_id=str(user_id).strip(),
        score=clamped,
        tier=tier,
        tier_label=AFFINITY_TIER_LABELS[tier],
        locked=bool(locked),
        updated_at=updated_at,
    )


async def resolve_user_affinity(
    user_id: str,
    *,
    memory_store: MemoryStore | None,
    access_config: AccessConfig,
    affinity_config: AffinityConfig,
) -> AffinitySnapshot:
    """Resolve effective affinity for ``user_id`` without creating empty DB rows.

    When ``access_config.is_owner(user_id)`` is true and no explicit affinity
    record has been saved in the database yet (``affinity_updated_at is None``),
    returns ``owner_default_score`` with ``locked=affinity_config.owner_auto_lock``.
    Unprofiled non-owner users return ``default_score`` with ``locked=False``.
    """
    uid = str(user_id or "").strip()
    min_s = affinity_config.min_score
    max_s = affinity_config.max_score
    default_s = clamp_score(affinity_config.default_score, min_s, max_s)
    is_owner = bool(uid and access_config.is_owner(uid))

    if memory_store is not None and uid:
        db_score, db_locked, updated_at = await memory_store.get_user_affinity(
            uid,
            default_score=default_s,
        )
    else:
        db_score, db_locked, updated_at = default_s, False, None

    if is_owner and updated_at is None:
        return make_affinity_snapshot(
            uid,
            affinity_config.owner_default_score,
            locked=affinity_config.owner_auto_lock,
            updated_at=None,
            min_score=min_s,
            max_score=max_s,
        )

    return make_affinity_snapshot(
        uid,
        db_score,
        locked=db_locked,
        updated_at=updated_at,
        min_score=min_s,
        max_score=max_s,
    )
