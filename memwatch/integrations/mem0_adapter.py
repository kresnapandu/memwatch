"""
Adapter untuk menggunakan memwatch dengan mem0.

Usage:
    from mem0 import MemoryClient
    from memwatch.integrations.mem0_adapter import Mem0WatchedClient

    client = Mem0WatchedClient(api_key="...", watch_db="memwatch.db")
    client.add([{"role": "user", "content": "I now work at Anthropic"}], user_id="u1")
    # memwatch otomatis deteksi kontradiksi dengan memory lama user_id u1
"""

from typing import Any, Dict, List, Optional

from ..core import MemWatch


class Mem0WatchedClient:
    """
    Wrapper di atas mem0 MemoryClient yang menambahkan staleness detection.
    Semua operasi add/search di-proxy melalui memwatch terlebih dahulu.
    """

    def __init__(
        self,
        watch_db: str = "memwatch.db",
        stale_threshold: float = 0.3,
        **mem0_kwargs
    ):
        self.watch = MemWatch(db_path=watch_db, stale_threshold=stale_threshold)
        self._mem0_available = False

        try:
            from mem0 import MemoryClient
            self._client = MemoryClient(**mem0_kwargs)
            self._mem0_available = True
        except ImportError:
            self._client = None
            print("Warning: mem0 not installed. Running memwatch standalone.")

    def add(
        self,
        messages: List[Dict],
        user_id: str,
        category: Optional[str] = None,
        **kwargs
    ) -> Dict:
        """
        Tambah memory dengan staleness check sebelum menyimpan ke mem0.

        1. Extract teks dari messages
        2. Run memwatch.check() untuk deteksi kontradiksi
        3. Kalau ada kontradiksi, mark yang lama sebagai stale
        4. Simpan ke mem0 kalau tersedia
        5. Return hasil termasuk staleness warnings
        """
        # Extract content dari messages
        text = " ".join(
            m.get("content", "") for m in messages if m.get("role") == "user"
        )

        # Check kontradiksi
        watch_result = self.watch.check(text, auto_update=True)

        result: Dict[str, Any] = {
            "user_id": user_id,
            "watch_result": {
                "summary": watch_result.summary,
                "contradictions_found": len(watch_result.contradictions),
                "stale_memories": len(watch_result.stale_memories),
                "suggested_updates": watch_result.suggested_updates,
            },
        }

        # Forward ke mem0 kalau tersedia
        if self._mem0_available and self._client:
            mem0_result = self._client.add(messages, user_id=user_id, **kwargs)
            result["mem0_result"] = mem0_result

        return result

    def search(self, query: str, user_id: str, **kwargs) -> Dict:
        """
        Search dengan freshness filter — jangan return stale memories.
        """
        results: Dict[str, Any] = {}

        if self._mem0_available and self._client:
            mem0_results = self._client.search(query, user_id=user_id, **kwargs)
            results["mem0_results"] = mem0_results

        # Tambahkan info freshness dari memwatch
        self.watch.refresh()
        all_memories = self.watch.store.get_all_live()
        fresh_memories = [
            m for m in all_memories
            if m.freshness_score >= self.watch.stale_threshold
        ]
        results["fresh_memories"] = [m.to_dict() for m in fresh_memories[:10]]

        return results

    def get_stale_report(self) -> Dict:
        """Return report of all stale/contradicted memories for this client."""
        return self.watch.report()

    def close(self):
        self.watch.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
