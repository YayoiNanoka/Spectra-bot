"""Reusable deterministic DirectorClient double for tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectra.director import DirectorDecision, DirectorResult


class FakeDirectorClient:
    """Lightweight deterministic DirectorClient double for group-chat tests."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], DirectorResult] | None = None,
        *,
        model: str = "fake-director",
    ) -> None:
        self._handler = handler
        self.model = model
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        self.calls.append(kwargs)
        if self._handler is not None:
            return self._handler(kwargs)
        pending = kwargs.get("pending_messages") or []
        mentioned = any(bool(m.get("is_mentioned_bot")) for m in pending)
        if mentioned and pending:
            target = next(
                (m for m in reversed(pending) if m.get("is_mentioned_bot")),
                pending[-1],
            )
            return DirectorResult(
                message_updates=[],
                decision=DirectorDecision(
                    action="reply",
                    target_msg_id=int(target["id"]),
                    should_quote=True,
                    effort="default",
                    reason="mentioned",
                ),
                model=self.model,
            )
        return DirectorResult(
            message_updates=[],
            decision=DirectorDecision(action="ignore", reason="director_ignore"),
            model=self.model,
        )

    async def close(self) -> None:
        return None
