"""QQ personal signature manager, diary auto-updater, and Agent tool."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from spectra.config import (
    DEFAULT_DIARY_SIGNATURE_PROMPT,
    AppConfig,
    render_bot_identity_placeholders,
)
from spectra.db import Database
from spectra.diary import DailyDiaryRecord, DiaryStore
from spectra.llm import LLMClient, ToolSpec
from spectra.model_transport import model_call_scope
from spectra.napcat import NapCatAdapter
from spectra.personas import PersonaStore

logger = logging.getLogger(__name__)

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS signature_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        signature_text TEXT NOT NULL,
        source TEXT NOT NULL,
        diary_date TEXT NOT NULL DEFAULT '',
        created_at INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_signature_history_source_created
        ON signature_history (source, created_at DESC);
    """,
)

_QUOTE_CHARS = " \t\r\n\"'“”「」"


@dataclass(slots=True, frozen=True)
class SignatureRecord:
    """Immutable row from the ``signature_history`` table."""

    id: int
    signature_text: str
    source: str
    diary_date: str
    created_at: int


def _clean_signature(raw: str, max_length: int) -> str:
    """Sanitize a raw signature string into a single line within ``max_length``."""
    if max_length <= 0:
        return ""
    text = " ".join(str(raw or "").split()).strip()
    while text:
        stripped = text.strip(_QUOTE_CHARS)
        if stripped == text:
            break
        text = stripped
    text = " ".join(text.split())
    return text[:max_length].strip()


class SignatureManager:
    """Manage QQ personal signature updates, history tracking, and diary sync."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        *,
        persona_store: PersonaStore,
        llm_client: LLMClient,
        diary_store: DiaryStore | None = None,
        adapter: NapCatAdapter | None = None,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._db = db
        self._config = config
        self._persona_store = persona_store
        self._llm_client = llm_client
        self._diary_store = diary_store
        self._adapter = adapter
        self._wall_clock_fn = wall_clock_fn

    @property
    def config(self) -> AppConfig:
        """Return the active :class:`AppConfig`."""
        return self._config

    def _tz(self) -> ZoneInfo:
        return ZoneInfo(self._config.session.timezone)

    async def init(self) -> None:
        """Apply SQLite schema migrations for ``signature_history``."""
        await self._db.migrate("signature", _MIGRATIONS)

    async def count_today_updates(
        self,
        source: str,
        *,
        now_ts: int | None = None,
    ) -> int:
        """Count signature updates for ``source`` since local ``00:00`` today."""
        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        local_dt = datetime.fromtimestamp(ts, tz=self._tz())
        start_of_day = datetime(
            local_dt.year,
            local_dt.month,
            local_dt.day,
            tzinfo=self._tz(),
        )
        start_ts = int(start_of_day.timestamp())
        row = await self._db.fetchone(
            "SELECT COUNT(*) AS cnt FROM signature_history "
            "WHERE source = ? AND created_at >= ?",
            (source, start_ts),
        )
        return int(row["cnt"]) if row is not None else 0

    async def apply_signature(
        self,
        text: str,
        *,
        source: str,
        diary_date: str = "",
        now_ts: int | None = None,
    ) -> str | None:
        """Clean and apply a QQ signature, logging history and diary linkage."""
        cleaned = _clean_signature(text, self._config.signature.max_length)
        if not cleaned or self._adapter is None:
            return None
        ok = await self._adapter.set_self_longnick(cleaned)
        if not ok:
            return None
        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        await self._db.execute(
            "INSERT INTO signature_history "
            "(signature_text, source, diary_date, created_at) "
            "VALUES (?, ?, ?, ?)",
            (cleaned, source, diary_date, ts),
        )
        if diary_date and self._diary_store is not None:
            await self._diary_store.set_signature_text(
                diary_date,
                cleaned,
                now_ts=ts,
            )
        return cleaned

    async def update_from_diary(
        self,
        diary: DailyDiaryRecord,
        *,
        trace_id: str | None = None,
    ) -> str | None:
        """Distill ``diary``'s public fields into a new QQ personal signature."""
        cfg = self._config.signature
        if not cfg.enabled or not cfg.update_after_diary or self._adapter is None:
            return None
        if not diary.public_diary.strip():
            logger.info(
                "Skipping signature update for %s: public_diary is empty.",
                diary.diary_date,
            )
            return None

        persona = await self._persona_store.resolve_effective_persona(
            group_id=None,
            user_id="",
            default_persona_id=self._config.session.default_persona_id,
        )
        prompt_tpl = (
            cfg.prompts.diary_signature_prompt.strip() or DEFAULT_DIARY_SIGNATURE_PROMPT
        )
        instruction = prompt_tpl.replace("{max_length}", str(cfg.max_length))
        rendered_persona = render_bot_identity_placeholders(
            persona.system_prompt,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
        )
        system_content = (
            f"{rendered_persona}\n\n{instruction}"
            if rendered_persona.strip()
            else instruction
        )
        user_content = (
            f"日记标题：{diary.title}\n"
            f"今日心情：{diary.mood}\n"
            f"公开日记：\n{diary.public_diary}"
        )
        try:
            scope_kw: dict[str, Any] = {
                "session_key": f"signature:{diary.diary_date}",
                "persona_id": persona.persona_id,
            }
            if trace_id is not None:
                scope_kw["trace_id"] = trace_id.strip() or None
            with model_call_scope(**scope_kw):
                resp = await self._llm_client.complete(
                    [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_content},
                    ],
                    session_key=f"signature:diary:{diary.diary_date}",
                    scene="signature",
                )
        except Exception:
            logger.exception(
                "Failed to generate signature from diary (%s).",
                diary.diary_date,
            )
            return None

        return await self.apply_signature(
            resp.content,
            source="diary",
            diary_date=diary.diary_date,
        )


def build_set_signature_tool(
    sig_manager: SignatureManager,
    *,
    is_owner: bool,
) -> ToolSpec:
    """Build a per-turn ``set_signature`` :class:`ToolSpec` capped at 1 call/turn."""
    used = False
    source = "owner" if is_owner else "self"

    async def _set_signature(signature: Any = "", **_ignored: Any) -> str:
        nonlocal used
        if used:
            return json.dumps(
                {"ok": False, "error": "本轮已经修改过一次个性签名了，请勿重复修改。"},
                ensure_ascii=False,
            )
        cfg = sig_manager.config.signature
        limit = cfg.daily_owner_limit if is_owner else cfg.daily_self_limit
        if limit <= 0:
            return json.dumps(
                {"ok": False, "error": "今日个性签名修改次数已达上限。"},
                ensure_ascii=False,
            )
        count = await sig_manager.count_today_updates(source)
        if count >= limit:
            return json.dumps(
                {"ok": False, "error": "今日个性签名修改次数已达上限。"},
                ensure_ascii=False,
            )
        applied = await sig_manager.apply_signature(
            str(signature or ""),
            source=source,
        )
        if applied is None:
            return json.dumps(
                {"ok": False, "error": "个性签名修改失败或内容为空。"},
                ensure_ascii=False,
            )
        used = True
        return json.dumps(
            {"ok": True, "signature": applied},
            ensure_ascii=False,
        )

    return ToolSpec(
        name="set_signature",
        description=(
            "更新自己的 QQ 个性签名（单行纯文本，不含用户隐私或换行）。"
            "每轮最多调用一次，并受每日修改次数上限约束。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "signature": {
                    "type": "string",
                    "description": "要设置的新 QQ 个性签名纯文本。",
                }
            },
            "required": ["signature"],
            "additionalProperties": False,
        },
        handler=_set_signature,
    )
