"""SQLite store. Single shared aiosqlite connection; writes serialised by an
``asyncio.Lock`` because aiosqlite multiplexes one connection across asyncio
tasks and a plain ``BEGIN`` from one coroutine clashes with another's open
transaction.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from ulid import ULID

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")


def _new_id() -> str:
    return str(ULID())


def _row_to_dict(row: aiosqlite.Row | sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}


def _rows_to_dicts(rows) -> list[dict[str, Any]]:
    return [{k: r[k] for k in r.keys()} for r in rows]


class MemoryStore:
    def __init__(self, database_path: str):
        self.database_path = database_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def open(self) -> None:
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.database_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA foreign_keys = ON")
        await self._conn.execute("PRAGMA journal_mode = WAL")
        await self._conn.execute("PRAGMA synchronous = NORMAL")
        await self._apply_schema()
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def _apply_schema(self) -> None:
        assert self._conn is not None
        sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        await self._conn.executescript(sql)

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("MemoryStore not open")
        return self._conn

    async def insert_turn(
        self,
        *,
        session_id: str,
        user_id: str | None,
        timestamp: str,
        messages: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> tuple[str, list[str]]:
        turn_id = _new_id()
        message_ids: list[str] = []
        async with self._tx():
            await self.conn.execute(
                "INSERT INTO turns (id, user_id, session_id, timestamp, messages_json, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    turn_id,
                    user_id,
                    session_id,
                    timestamp,
                    json.dumps(messages, ensure_ascii=False),
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
            for seq, msg in enumerate(messages):
                mid = _new_id()
                message_ids.append(mid)
                await self.conn.execute(
                    "INSERT INTO messages (id, turn_id, user_id, session_id, role, name, content, seq) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        mid,
                        turn_id,
                        user_id,
                        session_id,
                        msg.get("role", "user"),
                        msg.get("name"),
                        msg.get("content", ""),
                        seq,
                    ),
                )
        return turn_id, message_ids

    async def upsert_memory(
        self,
        *,
        user_id: str | None,
        session_id: str | None,
        type: str,
        category: str,
        key: str | None,
        value: str,
        summary: str | None,
        confidence: float,
        source: str,
        source_turn: str | None,
    ) -> dict[str, Any]:
        """Insert or supersede a memory.

        - same (user_id, category, key, value) on an active row → bump confidence
        - same (user_id, category, key) different value → INSERT new with
          supersedes=old.id, mark old.active=0
        - no key → de-dup by exact value within (user_id, category)

        Returns the row plus an `outcome` field: 'inserted' | 'confirmed' | 'superseded'.
        """
        now = _now_iso()
        async with self._tx():
            existing = await self._find_active_for_upsert(
                user_id, session_id, category, key, value
            )

            if existing is not None and existing["value"] == value:
                new_conf = min(1.0, max(existing["confidence"], confidence) + 0.05)
                await self.conn.execute(
                    "UPDATE memories SET confidence = ?, updated_at = ? WHERE id = ?",
                    (new_conf, now, existing["id"]),
                )
                refreshed = await self._get_memory(existing["id"])
                refreshed["outcome"] = "confirmed"
                return refreshed

            new_id = _new_id()
            supersedes = existing["id"] if existing is not None else None
            await self.conn.execute(
                "INSERT INTO memories "
                "(id, user_id, session_id, type, category, key, value, summary, confidence, "
                " source, source_session, source_turn, active, supersedes, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)",
                (
                    new_id,
                    user_id,
                    session_id,
                    type,
                    category,
                    key,
                    value,
                    summary,
                    confidence,
                    source,
                    session_id,
                    source_turn,
                    supersedes,
                    now,
                    now,
                ),
            )
            if supersedes is not None:
                await self.conn.execute(
                    "UPDATE memories SET active = 0, updated_at = ? WHERE id = ?",
                    (now, supersedes),
                )
            row = await self._get_memory(new_id)
            row["outcome"] = "superseded" if supersedes else "inserted"
            return row

    async def set_message_embedding(self, message_id: str, blob: bytes) -> None:
        async with self._tx():
            await self.conn.execute(
                "UPDATE messages SET embedding = ? WHERE id = ?",
                (blob, message_id),
            )

    async def set_memory_embedding(self, memory_id: str, blob: bytes) -> None:
        async with self._tx():
            await self.conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (blob, memory_id),
            )

    async def list_memories(self, user_id: str) -> list[dict[str, Any]]:
        async with self.conn.execute(
            "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at ASC",
            (user_id,),
        ) as cur:
            rows = await cur.fetchall()
        return _rows_to_dicts(rows)

    async def list_session_memories(self, session_id: str) -> list[dict[str, Any]]:
        async with self.conn.execute(
            "SELECT * FROM memories WHERE user_id IS NULL AND session_id IS ? "
            "ORDER BY created_at ASC",
            (session_id,),
        ) as cur:
            rows = await cur.fetchall()
        return _rows_to_dicts(rows)

    async def fts_messages(
        self,
        user_id: str | None,
        query: str,
        *,
        limit: int = 30,
        session_id: str | None = None,
        cross_session: bool = True,
    ) -> list[dict[str, Any]]:
        q = _fts_sanitize(query)
        if not q:
            return []
        if user_id is not None and cross_session:
            sql = (
                "SELECT m.*, t.timestamp AS turn_timestamp, "
                "       bm25(messages_fts) AS rank "
                "FROM messages_fts JOIN messages m ON m.rowid = messages_fts.rowid "
                "JOIN turns t ON t.id = m.turn_id "
                "WHERE messages_fts MATCH ? AND m.user_id = ? "
                "ORDER BY rank ASC LIMIT ?"
            )
            params: tuple = (q, user_id, limit)
        elif session_id is not None:
            sql = (
                "SELECT m.*, t.timestamp AS turn_timestamp, "
                "       bm25(messages_fts) AS rank "
                "FROM messages_fts JOIN messages m ON m.rowid = messages_fts.rowid "
                "JOIN turns t ON t.id = m.turn_id "
                "WHERE messages_fts MATCH ? AND m.session_id = ? "
                "ORDER BY rank ASC LIMIT ?"
            )
            params = (q, session_id, limit)
        else:
            return []
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return _rows_to_dicts(rows)

    async def search_messages(
        self,
        *,
        query: str,
        user_id: str | None,
        session_id: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if user_id is None and session_id is None:
            return []
        q = _fts_sanitize(query)
        if not q:
            return []
        clauses = ["messages_fts MATCH ?"]
        params: list[Any] = [q]
        if user_id is not None:
            clauses.append("m.user_id = ?")
            params.append(user_id)
        if session_id is not None:
            clauses.append("m.session_id = ?")
            params.append(session_id)
        sql = (
            "SELECT m.*, t.timestamp AS turn_timestamp, t.metadata_json AS turn_metadata, "
            "       bm25(messages_fts) AS rank "
            "FROM messages_fts JOIN messages m ON m.rowid = messages_fts.rowid "
            "JOIN turns t ON t.id = m.turn_id "
            "WHERE " + " AND ".join(clauses) + " ORDER BY rank ASC LIMIT ?"
        )
        params.append(limit)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return _rows_to_dicts(rows)

    async def delete_session(self, session_id: str) -> None:
        async with self._tx():
            async with self.conn.execute(
                "SELECT id, active, supersedes FROM memories "
                "WHERE source_session = ? OR session_id = ?",
                (session_id, session_id),
            ) as cur:
                deleting = _rows_to_dicts(await cur.fetchall())
            await self._repair_supersession_for_delete(deleting)
            await self.conn.execute(
                "DELETE FROM memories WHERE source_session = ? OR session_id = ?",
                (session_id, session_id),
            )
            await self.conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))

    async def delete_user(self, user_id: str) -> None:
        async with self._tx():
            await self.conn.execute(
                "UPDATE memories SET supersedes = NULL "
                "WHERE supersedes IN (SELECT id FROM memories WHERE user_id = ?)",
                (user_id,),
            )
            await self.conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            await self.conn.execute("DELETE FROM turns WHERE user_id = ?", (user_id,))

    async def _repair_supersession_for_delete(
        self, deleting: list[dict[str, Any]]
    ) -> None:
        """Pre-delete chain repair.

        For A → B → C with B being deleted: relink C → A so a later delete-C
        can still re-promote A. Active rows being deleted promote their closest
        surviving ancestor so the user is never left with zero active facts.
        """
        if not deleting:
            return

        by_id = {r["id"]: r for r in deleting}

        async def _walk_to_survivor(start: str | None) -> str | None:
            cursor = start
            while cursor and cursor in by_id:
                cursor = by_id[cursor].get("supersedes")
            return cursor

        now = _now_iso()

        for r in deleting:
            if not r["active"]:
                continue
            ancestor = await _walk_to_survivor(r.get("supersedes"))
            if ancestor:
                await self.conn.execute(
                    "UPDATE memories SET active = 1, updated_at = ? WHERE id = ?",
                    (now, ancestor),
                )

        placeholders = ",".join("?" * len(by_id))
        async with self.conn.execute(
            f"SELECT id, supersedes FROM memories WHERE supersedes IN ({placeholders})",
            tuple(by_id.keys()),
        ) as cur:
            survivors = _rows_to_dicts(await cur.fetchall())
        for s in survivors:
            new_super = await _walk_to_survivor(s["supersedes"])
            await self.conn.execute(
                "UPDATE memories SET supersedes = ?, updated_at = ? WHERE id = ?",
                (new_super, now, s["id"]),
            )

    async def _find_active_for_upsert(
        self,
        user_id: str | None,
        session_id: str | None,
        category: str,
        key: str | None,
        value: str,
    ) -> dict[str, Any] | None:
        # user_id=NULL memories are session-scoped so anonymous sessions don't collide.
        if user_id is None:
            scope_clause = "user_id IS NULL AND session_id IS ?"
            scope_params: tuple = (session_id,)
        else:
            scope_clause = "user_id = ?"
            scope_params = (user_id,)

        if key is not None:
            sql = (
                f"SELECT * FROM memories WHERE {scope_clause} AND category = ? AND key = ? "
                "AND active = 1 ORDER BY updated_at DESC LIMIT 1"
            )
            params = (*scope_params, category, key)
        else:
            sql = (
                f"SELECT * FROM memories WHERE {scope_clause} AND category = ? "
                "AND key IS NULL AND active = 1 AND value = ? "
                "ORDER BY updated_at DESC LIMIT 1"
            )
            params = (*scope_params, category, value)
        async with self.conn.execute(sql, params) as cur:
            row = await cur.fetchone()
        return _row_to_dict(row)

    async def _get_memory(self, memory_id: str) -> dict[str, Any]:
        async with self.conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ) as cur:
            row = await cur.fetchone()
        d = _row_to_dict(row)
        assert d is not None
        return d

    @asynccontextmanager
    async def _tx(self):
        async with self._write_lock:
            try:
                await self.conn.execute("BEGIN")
                yield
                await self.conn.commit()
            except Exception:
                await self.conn.rollback()
                raise


def _fts_sanitize(query: str) -> str:
    if not query:
        return ""
    tokens: list[str] = []
    for raw in query.split():
        cleaned = "".join(c for c in raw if c.isalnum() or c == "'")
        cleaned = cleaned.strip("'")
        if len(cleaned) < 2:
            continue
        tokens.append(f'"{cleaned}"')
    if not tokens:
        return ""
    return " OR ".join(tokens)
