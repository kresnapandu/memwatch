from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
from enum import Enum
import uuid
import json
import sqlite3


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    STALE = "stale"
    EXPIRED = "expired"
    CONTRADICTED = "contradicted"


@dataclass
class Memory:
    """Satu unit memory yang disimpan agent."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    key: str = ""                          # identifier unik, e.g. "user_employer"
    value: str = ""                        # nilai faktual, e.g. "Google"
    category: str = "general"             # tipe fakta, e.g. "employment", "location"
    source: str = "agent"                 # dari mana memory ini berasal
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0
    freshness_score: float = 1.0          # 0.0 (stale) - 1.0 (fresh)
    status: MemoryStatus = MemoryStatus.ACTIVE
    metadata: Dict[str, Any] = field(default_factory=dict)
    contradicted_by: Optional[str] = None  # id memory yang mengcontradiksi ini

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "key": self.key,
            "value": self.value,
            "category": self.category,
            "source": self.source,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "access_count": self.access_count,
            "freshness_score": round(self.freshness_score, 4),
            "status": self.status.value,
            "metadata": self.metadata,
            "contradicted_by": self.contradicted_by,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Memory":
        d = d.copy()
        d["created_at"] = datetime.fromisoformat(d["created_at"])
        d["last_accessed"] = datetime.fromisoformat(d["last_accessed"])
        d["status"] = MemoryStatus(d["status"])
        if isinstance(d.get("metadata"), str):
            d["metadata"] = json.loads(d["metadata"]) if d["metadata"] else {}
        return cls(**d)


class MemoryStore:
    """
    SQLite-backed persistent store untuk Memory objects.
    Thread-safe, mendukung concurrent reads.
    """

    STALE_THRESHOLD = 0.3

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id               TEXT PRIMARY KEY,
                key              TEXT NOT NULL,
                value            TEXT NOT NULL,
                category         TEXT NOT NULL DEFAULT 'general',
                source           TEXT NOT NULL DEFAULT 'agent',
                created_at       TEXT NOT NULL,
                last_accessed    TEXT NOT NULL,
                access_count     INTEGER NOT NULL DEFAULT 0,
                freshness_score  REAL NOT NULL DEFAULT 1.0,
                status           TEXT NOT NULL DEFAULT 'active',
                metadata         TEXT NOT NULL DEFAULT '{}',
                contradicted_by  TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_memories_key      ON memories(key);
            CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
            CREATE INDEX IF NOT EXISTS idx_memories_status   ON memories(status);
            CREATE INDEX IF NOT EXISTS idx_memories_freshness ON memories(freshness_score);
            CREATE INDEX IF NOT EXISTS idx_memories_created  ON memories(created_at);
        """)
        self._conn.commit()

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        d = dict(row)
        d["created_at"] = datetime.fromisoformat(d["created_at"])
        d["last_accessed"] = datetime.fromisoformat(d["last_accessed"])
        d["status"] = MemoryStatus(d["status"])
        d["metadata"] = json.loads(d["metadata"]) if d["metadata"] else {}
        return Memory(**d)

    def add(self, memory: Memory) -> Memory:
        self._conn.execute(
            """INSERT INTO memories
               (id, key, value, category, source, created_at, last_accessed,
                access_count, freshness_score, status, metadata, contradicted_by)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory.id,
                memory.key,
                memory.value,
                memory.category,
                memory.source,
                memory.created_at.isoformat(),
                memory.last_accessed.isoformat(),
                memory.access_count,
                memory.freshness_score,
                memory.status.value,
                json.dumps(memory.metadata),
                memory.contradicted_by,
            ),
        )
        self._conn.commit()
        return memory

    def get(self, memory_id: str) -> Optional[Memory]:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_memory(row) if row else None

    def get_by_key(self, key: str) -> Optional[Memory]:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE key = ? AND status = 'active' LIMIT 1",
            (key,),
        ).fetchone()
        return self._row_to_memory(row) if row else None

    def get_all_active(self) -> List[Memory]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE status = 'active' ORDER BY freshness_score DESC"
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_by_category(self, category: str) -> List[Memory]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE category = ? AND status = 'active'",
            (category,),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def update(self, memory: Memory) -> Memory:
        self._conn.execute(
            """UPDATE memories SET
               key=?, value=?, category=?, source=?, created_at=?, last_accessed=?,
               access_count=?, freshness_score=?, status=?, metadata=?, contradicted_by=?
               WHERE id=?""",
            (
                memory.key,
                memory.value,
                memory.category,
                memory.source,
                memory.created_at.isoformat(),
                memory.last_accessed.isoformat(),
                memory.access_count,
                memory.freshness_score,
                memory.status.value,
                json.dumps(memory.metadata),
                memory.contradicted_by,
                memory.id,
            ),
        )
        self._conn.commit()
        return memory

    def update_freshness(self, memory_id: str, score: float) -> None:
        new_status = MemoryStatus.STALE.value if score < self.STALE_THRESHOLD else MemoryStatus.ACTIVE.value
        self._conn.execute(
            "UPDATE memories SET freshness_score=?, status=? WHERE id=? AND status NOT IN ('expired','contradicted')",
            (round(score, 4), new_status, memory_id),
        )
        self._conn.commit()

    def mark_contradicted(self, memory_id: str, contradicted_by_id: str) -> None:
        self._conn.execute(
            "UPDATE memories SET status='contradicted', contradicted_by=? WHERE id=?",
            (contradicted_by_id, memory_id),
        )
        self._conn.commit()

    def expire_stale(self, threshold: float = 0.1) -> List[str]:
        rows = self._conn.execute(
            "SELECT id FROM memories WHERE freshness_score < ? AND status NOT IN ('expired','contradicted')",
            (threshold,),
        ).fetchall()
        ids = [r["id"] for r in rows]
        if ids:
            placeholders = ",".join("?" * len(ids))
            self._conn.execute(
                f"UPDATE memories SET status='expired' WHERE id IN ({placeholders})",
                ids,
            )
            self._conn.commit()
        return ids

    def search_similar(self, text: str, limit: int = 5) -> List[Memory]:
        words = [w for w in text.lower().split() if len(w) > 3]
        if not words:
            return self.get_all_active()[:limit]

        # Build OR conditions for each word
        conditions = " OR ".join(
            ["LOWER(value) LIKE ? OR LOWER(key) LIKE ?"] * len(words)
        )
        params = []
        for w in words:
            params.extend([f"%{w}%", f"%{w}%"])

        rows = self._conn.execute(
            f"""SELECT * FROM memories
                WHERE status = 'active' AND ({conditions})
                ORDER BY freshness_score DESC
                LIMIT ?""",
            params + [limit],
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def stats(self) -> Dict:
        row = self._conn.execute(
            """SELECT
               SUM(CASE WHEN status='active'       THEN 1 ELSE 0 END) as total_active,
               SUM(CASE WHEN status='stale'        THEN 1 ELSE 0 END) as total_stale,
               SUM(CASE WHEN status='expired'      THEN 1 ELSE 0 END) as total_expired,
               SUM(CASE WHEN status='contradicted' THEN 1 ELSE 0 END) as total_contradicted,
               AVG(CASE WHEN status='active' THEN freshness_score END) as avg_freshness_score,
               MIN(created_at) as oldest_created
            FROM memories"""
        ).fetchone()

        oldest_days = 0.0
        if row["oldest_created"]:
            from datetime import timezone as tz
            oldest = datetime.fromisoformat(row["oldest_created"])
            oldest_days = (datetime.now(timezone.utc) - oldest).total_seconds() / 86400

        return {
            "total_active": row["total_active"] or 0,
            "total_stale": row["total_stale"] or 0,
            "total_expired": row["total_expired"] or 0,
            "total_contradicted": row["total_contradicted"] or 0,
            "avg_freshness_score": round(row["avg_freshness_score"] or 0.0, 4),
            "oldest_memory_days": round(oldest_days, 1),
        }

    def close(self):
        self._conn.close()
