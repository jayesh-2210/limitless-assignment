"""
storage.py -- SQLite-backed storage for the runnable demo.

WHY SQLITE HERE, POSTGRES IN PRODUCTION (and what that trade-off costs us):
    SQLite needs no server, no setup, no Docker -- perfect for "clone and
    run." But it has no Row-Level Security. The production design
    (schema.sql + app/tenant.py) pushes tenant isolation down into the
    database itself, where it's enforced no matter which code path queries
    it -- "provable, not hopeful," as the README puts it.

    SQLite can't give us that guarantee. The next best thing -- and what
    this module does -- is to make tenant scoping IMPOSSIBLE TO FORGET at
    the application layer: every single read/write goes through this one
    `Store` class, and every method takes `tenant_id` as its first
    parameter and threads it into the WHERE clause. There is no code path
    in the demo that touches `messages` or `entities` without going through
    here. That's a meaningfully weaker guarantee than RLS+FORCE (a future
    method added carelessly to this class could still forget the filter),
    which is exactly why the production design uses Postgres RLS instead --
    this is a deliberate, documented demo simplification, not the
    recommended production approach.

FTS: SQLite's FTS5 extension stands in for Postgres's `tsvector`/GIN setup
in schema.sql -- same "full-text search is the always-on default, vector
search is an optional enrichment" idea from retrieval.py, just backed by a
different engine. No embeddings/vector path is wired up in the demo (it
would need an API key), which is itself a live demonstration of "the system
runs with no API keys."
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id   TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_key  TEXT NOT NULL,
    UNIQUE (tenant_id, entity_type, entity_key)
);

CREATE TABLE IF NOT EXISTS messages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id     TEXT NOT NULL,
    entity_id     INTEGER NOT NULL REFERENCES entities(id),
    author        TEXT NOT NULL,
    occurred_at   TEXT NOT NULL,     -- ISO-8601, sortable as text
    raw_text      TEXT NOT NULL,
    status_dim    TEXT,
    polarity      INTEGER NOT NULL DEFAULT 0,
    extraction_method TEXT NOT NULL DEFAULT 'regex'
);

-- Stand-in for Postgres's GIN-indexed tsvector column (schema.sql). FTS5
-- gives us the same "always-on, free, offline" full-text search property.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    raw_text, content='messages', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, raw_text) VALUES (new.id, new.raw_text);
END;

-- Stand-in for query_traces (schema.sql) -- same fields, same "trace every
-- question from day one" philosophy, just a lighter-weight table.
CREATE TABLE IF NOT EXISTS query_traces (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    question        TEXT NOT NULL,
    extracted_filters TEXT,
    retrieved_ids   TEXT,
    composer_mode   TEXT,
    answer          TEXT,
    latency_ms      INTEGER
);
"""


@dataclass(frozen=True)
class StoredMessage:
    id: int
    tenant_id: str
    entity_type: str
    entity_key: str
    author: str
    occurred_at: str
    raw_text: str
    status_dim: Optional[str]
    polarity: int
    extraction_method: str


class Store:
    """
    The single gateway to the database. See module docstring: every method
    is tenant-scoped on purpose, and this is the ONLY class allowed to issue
    SQL against `entities`/`messages`/`query_traces`.
    """

    def __init__(self, db_path: str):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @contextmanager
    def _cursor(self):
        cur = self._conn.cursor()
        try:
            yield cur
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        finally:
            cur.close()

    # ------------------------------------------------------------------
    # Entities
    # ------------------------------------------------------------------
    def get_or_create_entity(self, tenant_id: str, entity_type: str, entity_key: str) -> int:
        with self._cursor() as cur:
            cur.execute(
                "SELECT id FROM entities WHERE tenant_id = ? AND entity_type = ? AND entity_key = ?",
                (tenant_id, entity_type, entity_key),
            )
            row = cur.fetchone()
            if row:
                return row["id"]
            cur.execute(
                "INSERT INTO entities (tenant_id, entity_type, entity_key) VALUES (?, ?, ?)",
                (tenant_id, entity_type, entity_key),
            )
            return cur.lastrowid

    def find_entity(self, tenant_id: str, entity_type: str, entity_key: str) -> Optional[int]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT id FROM entities WHERE tenant_id = ? AND entity_type = ? AND entity_key = ?",
                (tenant_id, entity_type, entity_key),
            )
            row = cur.fetchone()
            return row["id"] if row else None

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def insert_message(
        self,
        *,
        tenant_id: str,
        entity_id: int,
        author: str,
        occurred_at: str,
        raw_text: str,
        status_dim: Optional[str],
        polarity: int,
        extraction_method: str,
    ) -> int:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO messages
                    (tenant_id, entity_id, author, occurred_at, raw_text, status_dim, polarity, extraction_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, entity_id, author, occurred_at, raw_text, status_dim, polarity, extraction_method),
            )
            return cur.lastrowid

    def recent_messages(self, tenant_id: str, limit: int = 50) -> list[StoredMessage]:
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT m.*, e.entity_type, e.entity_key
                FROM messages m JOIN entities e ON e.id = m.entity_id
                WHERE m.tenant_id = ?
                ORDER BY m.occurred_at DESC, m.id DESC
                LIMIT ?
                """,
                (tenant_id, limit),
            )
            return [self._row_to_message(row) for row in cur.fetchall()]

    def search_messages(
        self,
        *,
        tenant_id: str,
        entity_id: Optional[int],
        status_dim: Optional[str],
        window_start: str,
        window_end: str,
        query_text: str,
        limit: int = 25,
    ) -> list[StoredMessage]:
        """
        FTS-first retrieval -- the SQLite analogue of retrieval.py's
        `search_vector @@ plainto_tsquery(...)` path. Falls back to a plain
        time/filter scan (no text ranking) if the FTS query has no usable
        terms, so a question like "what's pending this week?" -- almost all
        stop-word-ish filter terms -- still returns time/filter-scoped
        results instead of nothing.
        """
        terms = _fts_query(query_text)

        filters = ["m.tenant_id = ?", "m.occurred_at >= ?", "m.occurred_at <= ?"]
        params: list = [tenant_id, window_start, window_end]
        if entity_id is not None:
            filters.append("m.entity_id = ?")
            params.append(entity_id)
        if status_dim is not None:
            filters.append("m.status_dim = ?")
            params.append(status_dim)
        where_clause = " AND ".join(filters)

        with self._cursor() as cur:
            if terms:
                cur.execute(
                    f"""
                    SELECT m.*, e.entity_type, e.entity_key, bm25(messages_fts) AS score
                    FROM messages_fts
                    JOIN messages m ON m.id = messages_fts.rowid
                    JOIN entities e ON e.id = m.entity_id
                    WHERE messages_fts MATCH ? AND {where_clause}
                    ORDER BY score
                    LIMIT ?
                    """,
                    (terms, *params, limit),
                )
                rows = cur.fetchall()
                if rows:
                    return [self._row_to_message(row) for row in rows]

            # Fallback: filter/time-scoped scan, most recent first. This is
            # what keeps "what's pending this week?" useful -- the query
            # text alone ("what's pending this week") doesn't FTS-match much
            # of anything verbatim, but the entity/status_dim/time filters
            # extracted from it do the real work.
            cur.execute(
                f"""
                SELECT m.*, e.entity_type, e.entity_key
                FROM messages m JOIN entities e ON e.id = m.entity_id
                WHERE {where_clause}
                ORDER BY m.occurred_at DESC
                LIMIT ?
                """,
                (*params, limit),
            )
            return [self._row_to_message(row) for row in cur.fetchall()]

    def load_by_ids(self, tenant_id: str, message_ids: list[int]) -> list[StoredMessage]:
        if not message_ids:
            return []
        placeholders = ",".join("?" for _ in message_ids)
        with self._cursor() as cur:
            cur.execute(
                f"""
                SELECT m.*, e.entity_type, e.entity_key
                FROM messages m JOIN entities e ON e.id = m.entity_id
                WHERE m.tenant_id = ? AND m.id IN ({placeholders})
                ORDER BY m.occurred_at ASC
                """,
                (tenant_id, *message_ids),
            )
            return [self._row_to_message(row) for row in cur.fetchall()]

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> StoredMessage:
        return StoredMessage(
            id=row["id"],
            tenant_id=row["tenant_id"],
            entity_type=row["entity_type"],
            entity_key=row["entity_key"],
            author=row["author"],
            occurred_at=row["occurred_at"],
            raw_text=row["raw_text"],
            status_dim=row["status_dim"],
            polarity=row["polarity"],
            extraction_method=row["extraction_method"],
        )

    # ------------------------------------------------------------------
    # Tracing -- same philosophy as app/tracing.py (trace every question
    # from day one), lighter-weight storage.
    # ------------------------------------------------------------------
    def record_trace(
        self,
        *,
        tenant_id: str,
        question: str,
        extracted_filters: dict,
        retrieved_ids: list[int],
        composer_mode: str,
        answer: str,
        latency_ms: int,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_traces
                    (tenant_id, created_at, question, extracted_filters, retrieved_ids, composer_mode, answer, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tenant_id,
                    datetime.utcnow().isoformat(),
                    question,
                    json.dumps(extracted_filters),
                    json.dumps(retrieved_ids),
                    composer_mode,
                    answer,
                    latency_ms,
                ),
            )

    def recent_traces(self, tenant_id: str, limit: int = 20) -> list[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM query_traces WHERE tenant_id = ? ORDER BY id DESC LIMIT ?",
                (tenant_id, limit),
            )
            return cur.fetchall()


# FTS5 chokes on bare punctuation/operators; strip the question down to
# alphanumeric "words" and drop very short/common tokens that would just
# match everything. This is intentionally simple -- it only needs to be good
# enough that entity-id-ish and distinctive-keyword-ish terms come through.
_FTS_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "what", "whats", "how",
    "any", "with", "from", "this", "that", "for", "of", "to", "in", "on",
    "and", "or", "do", "does", "did", "has", "have", "had",
})


def _fts_query(text: str) -> str:
    words = [w.lower() for w in __import__("re").findall(r"[A-Za-z0-9]+", text)]
    terms = [w for w in words if len(w) > 2 and w not in _FTS_STOPWORDS]
    if not terms:
        return ""
    # OR-combine -- we want recall here; precision comes from the
    # entity/status_dim/time filters layered on top in search_messages.
    return " OR ".join(terms)


def now_iso() -> str:
    return datetime.utcnow().isoformat()


def timer_ms_since(start: float) -> int:
    return int((time.monotonic() - start) * 1000)
