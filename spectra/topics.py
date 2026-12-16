"""Group-chat concurrent topic pool store backed by :class:`spectra.db.Database`."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import aiosqlite

from spectra.db import Database, Transaction
from spectra.messages import MessageRecord, _row_to_record

TopicStatus = Literal["active", "archived"]

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS topics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_key TEXT NOT NULL,
        title TEXT NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        participants_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
        created_seq INTEGER NOT NULL,
        last_msg_seq INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        last_active_at INTEGER NOT NULL,
        ended_at INTEGER,
        end_reason TEXT,
        msg_count INTEGER NOT NULL DEFAULT 0,
        bot_reply_count INTEGER NOT NULL DEFAULT 0,
        last_bot_seq INTEGER,
        consolidated INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_topics_session_status_seq
        ON topics (session_key, status, last_msg_seq);
    """,
)

_TCOLS = (
    "id, session_key, title, summary, participants_json, status, created_seq, "
    "last_msg_seq, created_at, last_active_at, ended_at, end_reason, msg_count, "
    "bot_reply_count, last_bot_seq, consolidated"
)
_MCOLS = (
    "id, group_id, user_id, sender_name, role, content, created_at, "
    "platform_message_id, reply_to_message_id, media_json, group_seq, topic_id"
)


def _group_id_of(session_key: str) -> str:
    sk = session_key.strip()
    if sk.startswith("private:"):
        raise ValueError("TopicStore only supports group sessions, not private chats.")
    gid = sk[len("group:") :].strip() if sk.startswith("group:") else sk
    if not gid:
        raise ValueError(f"Invalid empty group session_key: {session_key!r}")
    return gid


def _dedup(names: Sequence[Any]) -> list[str]:
    return list(dict.fromkeys(s for raw in names if (s := str(raw).strip())))


def _parse_names(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw.strip():
        return ()
    try:
        parsed = json.loads(raw)
    except Exception:
        return ()
    return tuple(_dedup(parsed)) if isinstance(parsed, list) else ()


def _dump_names(names: Sequence[str]) -> str:
    return json.dumps(_dedup(names), ensure_ascii=False, separators=(",", ":"))


@dataclass(slots=True, frozen=True)
class TopicRecord:
    """Immutable row from the ``topics`` table."""

    id: int
    session_key: str
    title: str
    summary: str
    participants: tuple[str, ...]
    status: TopicStatus
    created_seq: int
    last_msg_seq: int
    created_at: int
    last_active_at: int
    ended_at: int | None = None
    end_reason: str | None = None
    msg_count: int = 0
    bot_reply_count: int = 0
    last_bot_seq: int | None = None
    consolidated: bool = False


class ArchivedTopic(TopicRecord):
    """Archived topic snapshot returned by expiration or nightly reset."""


@dataclass(slots=True)
class ApplyDirectorUpdatesResult:
    """Outcome summary of applying a Director batch to the topic pool."""

    assigned_msg_ids: list[int] = field(default_factory=list)
    promoted_topics: list[TopicRecord] = field(default_factory=list)
    archived_topics: list[ArchivedTopic] = field(default_factory=list)
    ignored_updates: int = 0


def _to_topic(row: aiosqlite.Row, *, archived: bool = False) -> TopicRecord:
    cls = ArchivedTopic if archived else TopicRecord
    return cls(
        id=int(row["id"]),
        session_key=str(row["session_key"]),
        title=str(row["title"]),
        summary=str(row["summary"]),
        participants=_parse_names(row["participants_json"]),
        status=row["status"],
        created_seq=int(row["created_seq"]),
        last_msg_seq=int(row["last_msg_seq"]),
        created_at=int(row["created_at"]),
        last_active_at=int(row["last_active_at"]),
        ended_at=int(row["ended_at"]) if row["ended_at"] is not None else None,
        end_reason=str(row["end_reason"]) if row["end_reason"] is not None else None,
        msg_count=int(row["msg_count"]),
        bot_reply_count=int(row["bot_reply_count"]),
        last_bot_seq=(
            int(row["last_bot_seq"]) if row["last_bot_seq"] is not None else None
        ),
        consolidated=bool(row["consolidated"]),
    )


def _opt_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    return int(s) if s and s.lstrip("-").isdigit() else None


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return (
        obj.get(name, default)
        if isinstance(obj, Mapping)
        else getattr(obj, name, default)
    )


class TopicStore:
    """Async SQLite store for group-chat concurrent topic CRUD & expiration."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def init(self) -> None:
        await self._db.migrate("topics", _MIGRATIONS)

    async def list_active_topics(self, session_key: str) -> list[TopicRecord]:
        rows = await self._db.fetchall(
            f"SELECT {_TCOLS} FROM topics WHERE session_key = ? AND status = 'active' "
            "ORDER BY last_msg_seq DESC, id DESC",
            (session_key.strip(),),
        )
        return [_to_topic(r) for r in rows]

    async def list_recent_archived_topics(
        self, session_key: str, *, limit: int = 2
    ) -> list[TopicRecord]:
        if (cap := max(0, int(limit))) == 0:
            return []
        rows = await self._db.fetchall(
            f"SELECT {_TCOLS} FROM topics WHERE session_key = ? "
            "AND status = 'archived' ORDER BY ended_at DESC, id DESC LIMIT ?",
            (session_key.strip(), cap),
        )
        return [_to_topic(r) for r in rows]

    async def get_topic(self, topic_id: int) -> TopicRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_TCOLS} FROM topics WHERE id = ?", (int(topic_id),)
        )
        return _to_topic(row) if row is not None else None

    async def get_current_group_seq(self, group_id: str) -> int:
        if not (gid := str(group_id).strip()):
            return 0
        ctr = await self._db.fetchone(
            "SELECT last_seq FROM group_seq_counters WHERE group_id = ?", (gid,)
        )
        msg = await self._db.fetchone(
            "SELECT COALESCE(MAX(group_seq), 0) AS m FROM messages WHERE group_id = ?",
            (gid,),
        )
        return max(
            int(ctr["last_seq"]) if ctr is not None else 0,
            int(msg["m"]) if msg is not None else 0,
        )

    async def list_unassigned_messages(
        self,
        group_id: str,
        *,
        limit: int = 15,
        before_id: int | None = None,
        min_group_seq: int | None = None,
        since_ts: int | None = None,
    ) -> list[MessageRecord]:
        if (cap := max(0, int(limit))) == 0:
            return []
        clauses = ["group_id = ?", "topic_id IS NULL"]
        params: list[Any] = [str(group_id).strip()]
        if before_id is not None:
            clauses.append("id < ?")
            params.append(int(before_id))
        if min_group_seq is not None and int(min_group_seq) > 0:
            clauses.append("(group_seq IS NULL OR group_seq >= ?)")
            params.append(int(min_group_seq))
        if since_ts is not None and int(since_ts) > 0:
            clauses.append("created_at >= ?")
            params.append(int(since_ts))
        params.append(cap)
        rows = await self._db.fetchall(
            f"SELECT {_MCOLS} FROM messages "
            f"WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?",
            tuple(params),
        )
        rows.reverse()
        return [_row_to_record(r) for r in rows]

    async def get_topic_messages(
        self, group_id: str, topic_id: int, *, limit: int = 200
    ) -> list[MessageRecord]:
        if (cap := max(0, int(limit))) == 0:
            return []
        rows = await self._db.fetchall(
            f"SELECT {_MCOLS} FROM messages WHERE group_id = ? AND topic_id = ? "
            "ORDER BY id ASC LIMIT ?",
            (str(group_id).strip(), int(topic_id), cap),
        )
        return [_row_to_record(r) for r in rows]

    async def mark_consolidated(self, topic_id: int) -> bool:
        res = await self._db.execute(
            "UPDATE topics SET consolidated = 1 WHERE id = ?", (int(topic_id),)
        )
        return res.rowcount > 0

    async def _archive_rows(
        self, tx: Transaction, rows: Sequence[aiosqlite.Row], ts: int, reason: str
    ) -> list[ArchivedTopic]:
        out: list[ArchivedTopic] = []
        for row in rows:
            tid = int(row["id"])
            await tx.execute(
                "UPDATE topics SET status = 'archived', ended_at = ?, "
                "end_reason = ? WHERE id = ?",
                (ts, reason, tid),
            )
            upd = await tx.fetchone(f"SELECT {_TCOLS} FROM topics WHERE id = ?", (tid,))
            if upd is not None:
                out.append(_to_topic(upd, archived=True))  # type: ignore[arg-type]
        return out

    @asynccontextmanager
    async def _tx_scope(self, tx: Transaction | None) -> AsyncIterator[Transaction]:
        if tx is not None:
            yield tx
            return
        async with self._db.transaction() as new_tx:
            yield new_tx

    async def assign_message(
        self,
        session_key: str,
        msg_id: int,
        group_seq: int | None,
        topic_id: int,
        *,
        sender_name: str = "",
        summary_update: str | None = None,
        is_bot: bool = False,
        now: int | None = None,
        _tx: Transaction | None = None,
    ) -> TopicRecord | None:
        async with self._tx_scope(_tx) as tx:
            sk, gid = session_key.strip(), _group_id_of(session_key)
            ts = int(time.time()) if now is None else int(now)
            if not (
                trow := await tx.fetchone(
                    f"SELECT {_TCOLS} FROM topics WHERE id = ?", (int(topic_id),)
                )
            ):
                return None
            topic = _to_topic(trow)
            if topic.session_key != sk or topic.status != "active":
                return None
            mrow = await tx.fetchone(
                "SELECT group_id, sender_name, role, group_seq, topic_id "
                "FROM messages WHERE id = ?",
                (int(msg_id),),
            )
            if mrow is None or str(mrow["group_id"] or "") != gid:
                return None
            existing_tid = mrow["topic_id"]
            if existing_tid is not None and int(existing_tid) != topic.id:
                return None
            mseq = (
                int(mrow["group_seq"])
                if mrow["group_seq"] is not None
                else topic.last_msg_seq
            )
            seq = int(group_seq) if group_seq is not None else mseq
            sender = sender_name.strip() or str(mrow["sender_name"] or "").strip()
            bot = bool(is_bot) or str(mrow["role"]) == "assistant"
            same = existing_tid is not None and int(existing_tid) == topic.id
            if not same:
                await tx.execute(
                    "UPDATE messages SET topic_id = ? WHERE id = ? AND group_id = ?",
                    (topic.id, int(msg_id), gid),
                )
            summary = (
                summary_update.strip()
                if isinstance(summary_update, str) and summary_update.strip()
                else topic.summary
            )
            last_bot = (
                (
                    max(topic.last_bot_seq, seq)
                    if topic.last_bot_seq is not None
                    else seq
                )
                if bot
                else topic.last_bot_seq
            )
            params = (
                summary,
                _dump_names([*topic.participants, sender]),
                max(topic.last_msg_seq, seq),
                max(topic.last_active_at, ts),
                topic.msg_count + (0 if same else 1),
                topic.bot_reply_count + (1 if (bot and not same) else 0),
                last_bot,
                topic.id,
            )
            await tx.execute(
                "UPDATE topics SET summary=?, participants_json=?, last_msg_seq=?, "
                "last_active_at=?, msg_count=?, bot_reply_count=?, last_bot_seq=? "
                "WHERE id=?",
                params,
            )
            upd = await tx.fetchone(
                f"SELECT {_TCOLS} FROM topics WHERE id = ?", (topic.id,)
            )
            return _to_topic(upd) if upd is not None else None

    async def promote_topic(
        self,
        session_key: str,
        seed_msg_ids: Sequence[int],
        *,
        title: str,
        summary: str,
        current_seq: int,
        min_messages: int = 1,
        now: int | None = None,
        _tx: Transaction | None = None,
    ) -> TopicRecord | None:
        async with self._tx_scope(_tx) as tx:
            sk, gid = session_key.strip(), _group_id_of(session_key)
            ts = int(time.time()) if now is None else int(now)
            unique_ids: list[int] = []
            for raw in seed_msg_ids:
                val = _opt_int(raw)
                if val is None:
                    return None
                if val not in unique_ids:
                    unique_ids.append(val)
            if len(unique_ids) < max(1, int(min_messages)):
                return None
            ph = ", ".join("?" for _ in unique_ids)
            rows = await tx.fetchall(
                f"SELECT id, sender_name, role, created_at, group_seq FROM messages "
                f"WHERE id IN ({ph}) AND group_id = ? AND topic_id IS NULL "
                "ORDER BY id ASC",
                (*unique_ids, gid),
            )
            if len(rows) != len(unique_ids):
                return None
            seqs = [int(r["group_seq"]) for r in rows if r["group_seq"] is not None]
            bots = [r for r in rows if str(r["role"]) == "assistant"]
            bseqs = [int(r["group_seq"]) for r in bots if r["group_seq"] is not None]
            cats = [int(r["created_at"]) for r in rows]
            res = await tx.execute(
                "INSERT INTO topics (session_key, title, summary, participants_json, "
                "status, created_seq, last_msg_seq, created_at, last_active_at, "
                "msg_count, bot_reply_count, last_bot_seq, consolidated) "
                "VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, 0)",
                (
                    sk,
                    title.strip() or "未命名话题",
                    summary.strip(),
                    _dump_names([r["sender_name"] or "" for r in rows]),
                    min(seqs) if seqs else int(current_seq),
                    max(seqs) if seqs else int(current_seq),
                    min(cats) if cats else ts,
                    max(ts, max(cats) if cats else ts),
                    len(rows),
                    len(bots),
                    max(bseqs) if bseqs else None,
                ),
            )
            tid = res.lastrowid
            await tx.execute(
                f"UPDATE messages SET topic_id = ? "
                f"WHERE id IN ({ph}) AND group_id = ? AND topic_id IS NULL",
                (tid, *unique_ids, gid),
            )
            row = await tx.fetchone(f"SELECT {_TCOLS} FROM topics WHERE id = ?", (tid,))
            return _to_topic(row) if row is not None else None

    async def expire_stale_topics(
        self,
        session_key: str,
        current_seq: int,
        *,
        expire_after: int = 50,
        max_active: int = 8,
        now: int | None = None,
        _tx: Transaction | None = None,
    ) -> list[ArchivedTopic]:
        async with self._tx_scope(_tx) as tx:
            sk = session_key.strip()
            ts = int(time.time()) if now is None else int(now)
            stale = await tx.fetchall(
                f"SELECT {_TCOLS} FROM topics "
                "WHERE session_key = ? AND status = 'active' "
                "AND (? - last_msg_seq) >= ? ORDER BY last_msg_seq ASC, id ASC",
                (sk, int(current_seq), max(1, int(expire_after))),
            )
            archived = await self._archive_rows(tx, stale, ts, "inactive_50")
            active = await tx.fetchall(
                f"SELECT {_TCOLS} FROM topics WHERE session_key = ? "
                "AND status = 'active' ORDER BY last_msg_seq DESC, id DESC",
                (sk,),
            )
            cap = max(1, int(max_active))
            if len(active) > cap:
                archived.extend(
                    await self._archive_rows(tx, active[cap:], ts, "pool_overflow")
                )
            return archived

    async def archive_all_active_topics(
        self, session_key: str, *, reason: str = "nightly_reset", now: int | None = None
    ) -> list[ArchivedTopic]:
        sk = session_key.strip()
        ts = int(time.time()) if now is None else int(now)
        async with self._db.transaction() as tx:
            rows = await tx.fetchall(
                f"SELECT {_TCOLS} FROM topics WHERE session_key = ? "
                "AND status = 'active' ORDER BY last_msg_seq ASC, id ASC",
                (sk,),
            )
            return await self._archive_rows(
                tx, rows, ts, reason.strip() or "nightly_reset"
            )

    async def _assign_one(
        self,
        tx: Transaction,
        sk: str,
        upd: Any,
        msg_id: int,
        meta_map: Mapping[int, Mapping[str, Any]],
        ts: int,
    ) -> bool:
        tid = _opt_int(_field(upd, "topic_id"))
        if tid is None:
            return False
        meta = meta_map.get(msg_id, {})
        res = await self.assign_message(
            sk,
            msg_id,
            _opt_int(meta.get("group_seq")),
            tid,
            sender_name=str(meta.get("sender_name") or ""),
            summary_update=_field(upd, "summary_update"),
            is_bot=bool(meta.get("is_bot", False)),
            now=ts,
            _tx=tx,
        )
        return res is not None

    async def apply_director_updates(
        self,
        session_key: str,
        updates: Sequence[Any],
        *,
        current_seq: int,
        msg_meta: Mapping[int, Mapping[str, Any]] | None = None,
        expire_after: int = 50,
        max_active: int = 8,
        promote_min_messages: int = 3,
        now: int | None = None,
    ) -> ApplyDirectorUpdatesResult:
        sk = session_key.strip()
        _group_id_of(sk)
        ts = int(time.time()) if now is None else int(now)
        meta_map = msg_meta or {}
        out = ApplyDirectorUpdatesResult()
        async with self._db.transaction() as tx:
            for upd in updates:
                mid = _opt_int(_field(upd, "msg_id"))
                op = str(_field(upd, "topic_op", "none") or "none").strip().lower()
                if mid is None:
                    out.ignored_updates += 1
                elif op == "none":
                    continue
                elif op == "assign":
                    if await self._assign_one(tx, sk, upd, mid, meta_map, ts):
                        out.assigned_msg_ids.append(mid)
                    else:
                        out.ignored_updates += 1
                elif op == "promote_new":
                    raw_s = _field(upd, "seed_msg_ids", ())
                    it = (
                        raw_s
                        if isinstance(raw_s, Sequence)
                        and not isinstance(raw_s, str | bytes)
                        else ()
                    )
                    seeds = [v for s in it if (v := _opt_int(s)) is not None]
                    if mid not in seeds:
                        seeds.append(mid)
                    tp = await self.promote_topic(
                        sk,
                        seeds,
                        title=str(_field(upd, "title") or "").strip(),
                        summary=str(_field(upd, "summary") or "").strip(),
                        current_seq=current_seq,
                        min_messages=promote_min_messages,
                        now=ts,
                        _tx=tx,
                    )
                    if tp is not None:
                        out.promoted_topics.append(tp)
                    else:
                        out.ignored_updates += 1
                else:
                    out.ignored_updates += 1
            out.archived_topics = await self.expire_stale_topics(
                sk,
                current_seq,
                expire_after=expire_after,
                max_active=max_active,
                now=ts,
                _tx=tx,
            )
        return out
