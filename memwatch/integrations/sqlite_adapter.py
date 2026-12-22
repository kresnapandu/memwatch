"""
Adapter untuk membaca memory dari SQLite database yang sudah ada dan
menjalankan staleness check di atasnya tanpa mengubah schema database asli.
"""

import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..core import MemWatch
from ..store import Memory, MemoryStatus


def _quote_ident(name: str) -> str:
    """Quote identifier SQLite. Nama tabel/kolom tidak bisa diparameterkan,
    jadi tanpa quoting ini input seperti 'x; DROP TABLE y' masuk ke query."""
    if not name or "\x00" in name:
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return '"' + name.replace('"', '""') + '"'


class SQLiteWatchAdapter:
    """
    Read-only adapter yang membaca memory dari tabel SQLite existing
    dan menjalankan memwatch di atasnya.

    Cocok untuk:
    - Hermes agent yang menyimpan memory di SQLite
    - Sistem custom yang sudah ada
    - Migration dari database lama ke memwatch format

    Example:
        adapter = SQLiteWatchAdapter(
            source_db="my_agent.db",
            watch_db="memwatch.db",
            table_name="agent_memories",
            key_column="fact_key",
            value_column="fact_value",
        )
        adapter.sync()
        result = adapter.run_check("I just moved to Bandung")
        print(result["watch_result"].summary)
    """

    def __init__(
        self,
        source_db: str,
        watch_db: str = "memwatch.db",
        table_name: str = "memories",
        key_column: str = "key",
        value_column: str = "value",
        category_column: Optional[str] = "category",
        created_at_column: Optional[str] = "created_at",
    ):
        self.source_db = source_db
        self.table_name = table_name
        self.key_column = key_column
        self.value_column = value_column
        self.category_column = category_column
        self.created_at_column = created_at_column
        self.watch = MemWatch(db_path=watch_db)
        self._source_conn = sqlite3.connect(source_db, check_same_thread=False)
        self._source_conn.row_factory = sqlite3.Row

    def _build_select_query(self) -> str:
        """Build SELECT query dynamically based on available columns."""
        cols = [self.key_column, self.value_column]
        if self.category_column:
            cols.append(self.category_column)
        if self.created_at_column:
            cols.append(self.created_at_column)
        return f"SELECT {', '.join(_quote_ident(c) for c in cols)} FROM {_quote_ident(self.table_name)}"

    def sync(self) -> int:
        """
        Baca semua memories dari source database dan sync ke memwatch.
        Return jumlah memories yang disync.
        """
        try:
            rows = self._source_conn.execute(self._build_select_query()).fetchall()
        except sqlite3.OperationalError as e:
            raise RuntimeError(
                f"Could not read from '{self.table_name}' in '{self.source_db}': {e}"
            )

        count = 0
        for row in rows:
            key = row[self.key_column]
            value = row[self.value_column]

            if not key or not value:
                continue

            category = "general"
            if self.category_column and self.category_column in row.keys():
                category = row[self.category_column] or "general"

            # Try to parse created_at for accurate decay calculation
            created_at = datetime.now(timezone.utc)
            if self.created_at_column and self.created_at_column in row.keys():
                raw_ts = row[self.created_at_column]
                if raw_ts:
                    try:
                        parsed = datetime.fromisoformat(str(raw_ts))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=timezone.utc)
                        created_at = parsed
                    except (ValueError, TypeError):
                        pass  # fallback to now

            # Add or update in memwatch store
            key, value = str(key), str(value)
            existing = self.watch.store.get_by_key(key)
            if existing:
                if existing.value != value:
                    # Nilai berubah di source → fakta baru, reset umur decay
                    existing.value = value
                    existing.created_at = created_at
                    existing.last_accessed = max(existing.last_accessed, created_at)
                    existing.status = MemoryStatus.ACTIVE
                existing.category = category
                self.watch.store.update(existing)
            else:
                mem = Memory(
                    key=key,
                    value=value,
                    category=category,
                    source="sqlite_adapter",
                    created_at=created_at,
                    last_accessed=created_at,
                )
                self.watch.store.add(mem)

            count += 1

        return count

    def run_check(self, new_text: str, auto_sync: bool = True) -> Dict:
        """
        Sync terbaru lalu run staleness check.

        Args:
            new_text: Informasi baru yang ingin dicek kontradiksinya
            auto_sync: Kalau True, sync dari source DB sebelum check

        Returns:
            dict: {"synced_count": int, "watch_result": WatchResult}
        """
        synced = 0
        if auto_sync:
            synced = self.sync()

        result = self.watch.check(new_text)
        return {
            "synced_count": synced,
            "watch_result": result,
        }

    def get_staleness_report(self) -> Dict:
        """Get full staleness report for all synced memories."""
        return self.watch.report()

    def list_stale(self, threshold: Optional[float] = None) -> List[Memory]:
        """Return list of memories below freshness threshold."""
        th = self.watch.stale_threshold if threshold is None else threshold
        self.watch.refresh()
        return [
            m for m in self.watch.store.get_all_live()
            if m.freshness_score < th
        ]

    def close(self):
        self._source_conn.close()
        self.watch.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
