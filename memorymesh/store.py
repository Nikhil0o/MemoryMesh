"""SQLite storage layer for MemoryMesh."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

from memorymesh.models import DecisionLog, Edge, EdgeType, Memory, MemoryStatus, Source, Support
from memorymesh.normalize import canonical_context_json

DEFAULT_SOURCES: tuple[Source, ...] = (
    Source(id="official_log", name="Official Log", type="system_log", trust=0.95),
    Source(id="monitoring_agent", name="Monitoring Agent", type="automated_monitor", trust=0.90),
    Source(id="engineer", name="Engineer", type="human_expert", trust=0.80),
    Source(id="team_chat", name="Team Chat", type="chat", trust=0.60),
    Source(id="anonymous", name="Anonymous", type="untrusted", trust=0.20),
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    trust REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    entity TEXT NOT NULL,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    context_json TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    recorded_at TEXT NOT NULL,
    confidence REAL NOT NULL,
    status TEXT NOT NULL,
    needs_review INTEGER NOT NULL DEFAULT 0,
    review_reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_scope
    ON memories (entity, attribute, context_json);

CREATE INDEX IF NOT EXISTS idx_memories_status
    ON memories (status);

CREATE TABLE IF NOT EXISTS supports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL REFERENCES memories(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    score REAL NOT NULL,
    raw_text TEXT NOT NULL,
    claim_date TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_supports_memory
    ON supports (memory_id);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_id TEXT NOT NULL REFERENCES memories(id),
    to_id TEXT NOT NULL REFERENCES memories(id),
    type TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON edges (from_id);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges (to_id);

CREATE TABLE IF NOT EXISTS decision_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_json TEXT NOT NULL,
    action TEXT NOT NULL,
    compared_memory_ids_json TEXT NOT NULL,
    scores_json TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    explanation TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
"""


class MemoryStore:
    """SQLite-backed repository for memories, provenance, edges, sources, and decision logs."""

    def __init__(self, db_path: str | Path = "memorymesh.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)
        with self.transaction():
            for source in DEFAULT_SOURCES:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO sources (id, name, type, trust)
                    VALUES (?, ?, ?, ?)
                    """,
                    (source.id, source.name, source.type, source.trust),
                )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a block inside a single atomic SQLite transaction."""
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                self._conn.execute("BEGIN")
            self._tx_depth += 1
            try:
                yield self._conn
                self._tx_depth -= 1
                if is_outer:
                    self._conn.execute("COMMIT")
            except Exception:
                self._tx_depth -= 1
                if is_outer:
                    self._conn.execute("ROLLBACK")
                raise

    def reset(self) -> None:
        """Clear all memories, supports, edges, and decision logs, preserving default sources."""
        with self.transaction():
            self._conn.execute("DELETE FROM decision_logs")
            self._conn.execute("DELETE FROM edges")
            self._conn.execute("DELETE FROM supports")
            self._conn.execute("DELETE FROM memories")
            for source in DEFAULT_SOURCES:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO sources (id, name, type, trust)
                    VALUES (?, ?, ?, ?)
                    """,
                    (source.id, source.name, source.type, source.trust),
                )

    # ---- Sources ----

    def upsert_source(self, source: Source) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO sources (id, name, type, trust)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    type = excluded.type,
                    trust = excluded.trust
                """,
                (source.id, source.name, source.type, source.trust),
            )

    def get_source(self, source_id: str) -> Source | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, type, trust FROM sources WHERE id = ?",
                (source_id,),
            ).fetchone()
        if row is None:
            return None
        return Source(id=row["id"], name=row["name"], type=row["type"], trust=row["trust"])

    def list_sources(self) -> list[Source]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, type, trust FROM sources ORDER BY trust DESC, id ASC"
            ).fetchall()
        return [Source(id=r["id"], name=r["name"], type=r["type"], trust=r["trust"]) for r in rows]

    # ---- Memories ----

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            entity=row["entity"],
            attribute=row["attribute"],
            value=row["value"],
            context=json.loads(row["context_json"]),
            valid_from=date.fromisoformat(row["valid_from"]),
            valid_to=date.fromisoformat(row["valid_to"]) if row["valid_to"] else None,
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
            confidence=row["confidence"],
            status=row["status"],
            needs_review=bool(row["needs_review"]),
            review_reason=row["review_reason"],
        )

    def insert_memory(self, memory: Memory) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO memories (
                    id, entity, attribute, value, context_json,
                    valid_from, valid_to, recorded_at, confidence,
                    status, needs_review, review_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.id,
                    memory.entity,
                    memory.attribute,
                    memory.value,
                    canonical_context_json(memory.context),
                    memory.valid_from.isoformat(),
                    memory.valid_to.isoformat() if memory.valid_to else None,
                    memory.recorded_at.isoformat(),
                    memory.confidence,
                    memory.status,
                    1 if memory.needs_review else 0,
                    memory.review_reason,
                ),
            )

    def update_memory(self, memory: Memory) -> None:
        with self.transaction():
            self._conn.execute(
                """
                UPDATE memories SET
                    value = ?,
                    valid_from = ?,
                    valid_to = ?,
                    confidence = ?,
                    status = ?,
                    needs_review = ?,
                    review_reason = ?
                WHERE id = ?
                """,
                (
                    memory.value,
                    memory.valid_from.isoformat(),
                    memory.valid_to.isoformat() if memory.valid_to else None,
                    memory.confidence,
                    memory.status,
                    1 if memory.needs_review else 0,
                    memory.review_reason,
                    memory.id,
                ),
            )

    def get_memory(self, memory_id: str) -> Memory | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        *,
        entity: str | None = None,
        attribute: str | None = None,
        context: dict[str, str] | None = None,
        statuses: tuple[MemoryStatus, ...] | None = None,
        needs_review_only: bool = False,
    ) -> list[Memory]:
        clauses: list[str] = []
        params: list[object] = []
        if entity is not None:
            clauses.append("entity = ?")
            params.append(entity)
        if attribute is not None:
            clauses.append("attribute = ?")
            params.append(attribute)
        if context is not None:
            clauses.append("context_json = ?")
            params.append(canonical_context_json(context))
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)
        if needs_review_only:
            clauses.append("needs_review = 1")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM memories {where} ORDER BY valid_from ASC, recorded_at ASC, id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_memory(r) for r in rows]

    # ---- Supports ----

    def insert_support(self, support: Support) -> int:
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO supports (
                    memory_id, source_id, score, raw_text, claim_date, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    support.memory_id,
                    support.source_id,
                    support.score,
                    support.raw_text,
                    support.claim_date.isoformat(),
                    support.recorded_at.isoformat(),
                ),
            )
            return int(cur.lastrowid)

    def get_supports(self, memory_id: str) -> list[Support]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM supports WHERE memory_id = ? ORDER BY recorded_at ASC, id ASC",
                (memory_id,),
            ).fetchall()
        return [
            Support(
                id=r["id"],
                memory_id=r["memory_id"],
                source_id=r["source_id"],
                score=r["score"],
                raw_text=r["raw_text"],
                claim_date=date.fromisoformat(r["claim_date"]),
                recorded_at=datetime.fromisoformat(r["recorded_at"]),
            )
            for r in rows
        ]

    # ---- Edges ----

    def insert_edge(self, edge: Edge) -> int:
        with self.transaction():
            # Avoid duplicate identical edges
            existing = self._conn.execute(
                "SELECT id FROM edges WHERE from_id = ? AND to_id = ? AND type = ?",
                (edge.from_id, edge.to_id, edge.type),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            cur = self._conn.execute(
                "INSERT INTO edges (from_id, to_id, type) VALUES (?, ?, ?)",
                (edge.from_id, edge.to_id, edge.type),
            )
            return int(cur.lastrowid)

    def update_edge_target(self, old_to_id: str, new_to_id: str, edge_type: EdgeType) -> None:
        with self.transaction():
            self._conn.execute(
                "UPDATE edges SET to_id = ? WHERE to_id = ? AND type = ?",
                (new_to_id, old_to_id, edge_type),
            )

    def list_edges(
        self,
        *,
        from_id: str | None = None,
        to_id: str | None = None,
        edge_type: EdgeType | None = None,
    ) -> list[Edge]:
        clauses: list[str] = []
        params: list[object] = []
        if from_id is not None:
            clauses.append("from_id = ?")
            params.append(from_id)
        if to_id is not None:
            clauses.append("to_id = ?")
            params.append(to_id)
        if edge_type is not None:
            clauses.append("type = ?")
            params.append(edge_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, from_id, to_id, type FROM edges {where} ORDER BY id ASC",
                params,
            ).fetchall()
        return [
            Edge(id=r["id"], from_id=r["from_id"], to_id=r["to_id"], type=r["type"]) for r in rows
        ]

    # ---- Decision Log ----

    def append_decision_log(self, log: DecisionLog) -> int:
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO decision_logs (
                    claim_json, action, compared_memory_ids_json,
                    scores_json, rule_id, explanation, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(log.claim, default=str),
                    log.action,
                    json.dumps(log.compared_memory_ids),
                    json.dumps(log.scores),
                    log.rule_id,
                    log.explanation,
                    log.timestamp.isoformat(),
                ),
            )
            return int(cur.lastrowid)

    def list_decision_logs(self, action: str | None = None) -> list[DecisionLog]:
        with self._lock:
            if action:
                rows = self._conn.execute(
                    "SELECT * FROM decision_logs WHERE action = ? ORDER BY id ASC",
                    (action,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM decision_logs ORDER BY id ASC").fetchall()
        return [
            DecisionLog(
                id=r["id"],
                claim=json.loads(r["claim_json"]),
                action=r["action"],
                compared_memory_ids=json.loads(r["compared_memory_ids_json"]),
                scores=json.loads(r["scores_json"]),
                rule_id=r["rule_id"],
                explanation=r["explanation"],
                timestamp=datetime.fromisoformat(r["timestamp"]),
            )
            for r in rows
        ]
