import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    STALE = "stale"
    EXPIRED = "expired"
    CONTRADICTED = "contradicted"


# Status yang masih "hidup": masih dipakai agent, masih di-rescore, dan masih
# bisa dicek kontradiksinya. STALE = sudah lewat threshold tapi belum di-expire.
LIVE_STATUSES = (MemoryStatus.ACTIVE.value, MemoryStatus.STALE.value)
_LIVE_SQL = "status IN ('active','stale')"


def _parse_ts(value: str) -> datetime:
    """Parse ISO timestamp; timestamp naive dianggap UTC."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


_WORD_RE = re.compile(r"[\w@.+-]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Lowercase tokens tanpa tanda baca di ujung ("google." -> "google")."""
    return [t.strip(".-+") for t in _WORD_RE.findall(text.lower()) if t.strip(".-+")]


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
        d["created_at"] = _parse_ts(d["created_at"])
        d["last_accessed"] = _parse_ts(d["last_accessed"])
        d["status"] = MemoryStatus(d["status"])
        if isinstance(d.get("metadata"), str):
            d["metadata"] = json.loads(d["metadata"]) if d["metadata"] else {}
        return cls(**d)


class MemoryStore:
    """
    SQLite-backed persistent store untuk Memory objects.

    Thread-safe: satu koneksi dibagi antar thread, setiap operasi dijaga
    oleh RLock. Database file memakai WAL agar reader lain (proses lain)
    tidak terblokir oleh writer.
    """

    STALE_THRESHOLD = 0.3

    def __init__(self, db_path: str = ":memory:", stale_threshold: float = STALE_THRESHOLD):
        self.db_path = db_path
        self.stale_threshold = stale_threshold
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:" and not db_path.startswith("file::memory:"):
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.DatabaseError:
                pass  # mis. filesystem yang tidak mendukung WAL
        self._init_schema()

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        # Fetch harus terjadi di dalam lock: cursor dari koneksi bersama
        # tidak aman dibaca sementara thread lain mengeksekusi query.
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            row: Optional[sqlite3.Row] = self._conn.execute(sql, params).fetchone()
            return row

    def _write(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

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
        d["created_at"] = _parse_ts(d["created_at"])
        d["last_accessed"] = _parse_ts(d["last_accessed"])
        d["status"] = MemoryStatus(d["status"])
        d["metadata"] = json.loads(d["metadata"]) if d["metadata"] else {}
        return Memory(**d)

    def add(self, memory: Memory) -> Memory:
        self._write(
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
        return memory

    def get(self, memory_id: str) -> Optional[Memory]:
        row = self._fetchone(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        )
        return self._row_to_memory(row) if row else None

    def get_by_key(self, key: str, include_stale: bool = True) -> Optional[Memory]:
        """
        Ambil memory hidup untuk key ini. Default termasuk status STALE —
        memory stale masih ada (hanya kurang dipercaya) sampai di-expire.
        """
        statuses = "status IN ('active','stale')" if include_stale else "status = 'active'"
        row = self._fetchone(
            f"SELECT * FROM memories WHERE key = ? AND {statuses} "
            "ORDER BY created_at DESC LIMIT 1",
            (key,),
        )
        return self._row_to_memory(row) if row else None

    def get_all_active(self) -> List[Memory]:
        """Memory berstatus ACTIVE saja (freshness >= stale threshold)."""
        rows = self._fetchall(
            "SELECT * FROM memories WHERE status = 'active' ORDER BY freshness_score DESC"
        )
        return [self._row_to_memory(r) for r in rows]

    def get_all_live(self) -> List[Memory]:
        """Memory ACTIVE + STALE: semua yang belum expired/contradicted."""
        rows = self._fetchall(
            f"SELECT * FROM memories WHERE {_LIVE_SQL} ORDER BY freshness_score DESC"
        )
        return [self._row_to_memory(r) for r in rows]

    def get_all(self, status: Optional[str] = None) -> List[Memory]:
        if status:
            rows = self._fetchall(
                "SELECT * FROM memories WHERE status = ? ORDER BY created_at", (status,)
            )
        else:
            rows = self._fetchall("SELECT * FROM memories ORDER BY created_at")
        return [self._row_to_memory(r) for r in rows]

    def get_by_category(self, category: str) -> List[Memory]:
        rows = self._fetchall(
            f"SELECT * FROM memories WHERE category = ? AND {_LIVE_SQL}",
            (category,),
        )
        return [self._row_to_memory(r) for r in rows]

    def update(self, memory: Memory) -> Memory:
        self._write(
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
        return memory

    def update_freshness(
        self, memory_id: str, score: float, stale_threshold: Optional[float] = None
    ) -> None:
        """
        Simpan score baru. Status ACTIVE/STALE diturunkan dari score —
        memory STALE yang kembali segar (mis. sering diakses) jadi ACTIVE lagi.
        """
        th = self.stale_threshold if stale_threshold is None else stale_threshold
        new_status = MemoryStatus.STALE.value if score < th else MemoryStatus.ACTIVE.value
        self._write(
            f"UPDATE memories SET freshness_score=?, status=? WHERE id=? AND {_LIVE_SQL}",
            (round(score, 4), new_status, memory_id),
        )

    def update_freshness_many(
        self, scores: Dict[str, float], stale_threshold: Optional[float] = None
    ) -> None:
        """Batch update_freshness dalam satu transaksi."""
        th = self.stale_threshold if stale_threshold is None else stale_threshold
        rows = [
            (
                round(score, 4),
                MemoryStatus.STALE.value if score < th else MemoryStatus.ACTIVE.value,
                mid,
            )
            for mid, score in scores.items()
        ]
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                f"UPDATE memories SET freshness_score=?, status=? WHERE id=? AND {_LIVE_SQL}",
                rows,
            )
            self._conn.commit()

    def mark_contradicted(self, memory_id: str, contradicted_by_id: str) -> None:
        self._write(
            "UPDATE memories SET status='contradicted', contradicted_by=? WHERE id=?",
            (contradicted_by_id, memory_id),
        )

    def expire_stale(self, threshold: float = 0.1) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM memories WHERE freshness_score < ? AND {_LIVE_SQL}",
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
        words = sorted({w for w in tokenize(text) if len(w) > 3})
        if not words:
            return self.get_all_live()[:limit]

        # Escape wildcard LIKE supaya "100%" atau "a_b" dicocokkan literal
        def esc(w: str) -> str:
            return w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

        conditions = " OR ".join(
            ["LOWER(value) LIKE ? ESCAPE '\\' OR LOWER(key) LIKE ? ESCAPE '\\'"] * len(words)
        )
        params: List[Any] = []
        for w in words:
            params.extend([f"%{esc(w)}%", f"%{esc(w)}%"])

        rows = self._fetchall(
            f"""SELECT * FROM memories
                WHERE {_LIVE_SQL} AND ({conditions})
                ORDER BY freshness_score DESC
                LIMIT ?""",
            params + [limit],
        )
        return [self._row_to_memory(r) for r in rows]

    def stats(self) -> Dict:
        row = self._fetchone(
            """SELECT
               SUM(CASE WHEN status='active'       THEN 1 ELSE 0 END) as total_active,
               SUM(CASE WHEN status='stale'        THEN 1 ELSE 0 END) as total_stale,
               SUM(CASE WHEN status='expired'      THEN 1 ELSE 0 END) as total_expired,
               SUM(CASE WHEN status='contradicted' THEN 1 ELSE 0 END) as total_contradicted,
               AVG(CASE WHEN status IN ('active','stale') THEN freshness_score END) as avg_freshness_score,
               MIN(created_at) as oldest_created
            FROM memories"""
        )
        assert row is not None  # aggregate query selalu mengembalikan satu baris

        oldest_days = 0.0
        if row["oldest_created"]:
            oldest = _parse_ts(row["oldest_created"])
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
        with self._lock:
            self._conn.close()
