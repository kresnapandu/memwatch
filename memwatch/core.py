from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

from .store import Memory, MemoryStore, MemoryStatus
from .scorer import FreshnessScorer
from .detector import ContradictionDetector, ContradictionResult
from .ttl_config import TTLConfig


@dataclass
class WatchResult:
    """Hasil dari mw.check() — ringkasan semua yang ditemukan."""
    stale_memories: List[Memory]                # memories yang sudah stale
    contradictions: List[ContradictionResult]   # kontradiksi yang ditemukan
    expired_count: int                          # berapa yang di-expire otomatis
    suggested_updates: List[Dict]               # update yang disarankan
    summary: str                                # human-readable summary


class MemWatch:
    """
    Main interface untuk memwatch.

    Usage:
        mw = MemWatch()

        # Tambah memory
        mw.add("employer", "Google", category="employment")
        mw.add("city", "Jakarta", category="location")

        # Cek apakah ada yang stale atau tercontradiksi saat info baru masuk
        result = mw.check("I moved to Surabaya for my new job at Anthropic")

        # Lihat kondisi semua memory
        report = mw.report()

        # Refresh skor semua memory secara manual
        mw.refresh()
    """

    def __init__(
        self,
        db_path: str = "memwatch.db",
        ttl_config: Optional[TTLConfig] = None,
        stale_threshold: float = 0.3,
        auto_expire: bool = True,
        use_embeddings: bool = True,
    ):
        self.store = MemoryStore(db_path)
        self.scorer = FreshnessScorer(ttl_config)
        self.detector = ContradictionDetector(self.store, use_embeddings)
        self.stale_threshold = stale_threshold
        self.auto_expire = auto_expire

    def add(
        self,
        key: str,
        value: str,
        category: str = "general",
        source: str = "agent",
        metadata: Optional[Dict] = None,
    ) -> Memory:
        """
        Tambah memory baru.

        Args:
            key: Identifier unik, e.g. "user_employer"
            value: Nilai faktual, e.g. "Google"
            category: Tipe memory (lihat MemoryCategory)
            source: Asal memory ("agent", "user", "system")
            metadata: Data tambahan apapun

        Returns:
            Memory: Object memory yang baru dibuat
        """
        # Cek apakah key sudah ada — kalau ada, update instead of duplicate
        existing = self.store.get_by_key(key)
        if existing:
            existing.value = value
            existing.category = category
            existing.source = source
            existing.last_accessed = datetime.now(timezone.utc)
            existing.freshness_score = 1.0
            existing.status = MemoryStatus.ACTIVE
            existing.metadata = metadata or {}
            return self.store.update(existing)

        memory = Memory(
            key=key,
            value=value,
            category=category,
            source=source,
            metadata=metadata or {},
        )
        return self.store.add(memory)

    def check(
        self,
        new_text: str,
        category: Optional[str] = None,
        auto_update: bool = False,
    ) -> WatchResult:
        """
        Cek apakah teks baru mengandung kontradiksi dengan memory yang ada,
        dan refresh freshness score semua memory.

        Args:
            new_text: Informasi baru yang masuk (dari user atau environment)
            category: Filter ke kategori tertentu
            auto_update: Kalau True, otomatis mark contradicted memories sebagai stale

        Returns:
            WatchResult: Ringkasan hasil check
        """
        # 1. Refresh semua freshness scores
        all_memories = self.store.get_all_active()
        for mem in all_memories:
            new_score = self.scorer.score(mem)
            self.store.update_freshness(mem.id, new_score)

        # 2. Deteksi kontradiksi
        contradictions = self.detector.check(new_text, category)

        # 3. Auto-update kalau diminta
        if auto_update:
            for result in contradictions:
                if result.contradicted_memory and result.confidence > 0.6:
                    self.store.mark_contradicted(
                        result.contradicted_memory.id,
                        "new_text_input"
                    )

        # 4. Cari stale memories (re-fetch after score updates)
        stale = [
            m for m in self.store.get_all_active()
            if m.freshness_score < self.stale_threshold
        ]

        # 5. Auto-expire kalau diaktifkan
        expired_ids = []
        if self.auto_expire:
            expired_ids = self.store.expire_stale(threshold=0.1)

        # 6. Build suggested updates
        suggested_updates = []
        for result in contradictions:
            if result.contradicted_memory:
                suggested_updates.append({
                    "action": result.suggested_action,
                    "memory_key": result.contradicted_memory.key,
                    "old_value": result.contradicted_memory.value,
                    "reason": result.reason,
                    "confidence": result.confidence,
                })

        # 7. Build human-readable summary
        parts = []
        if contradictions:
            parts.append(f"{len(contradictions)} contradiction(s) detected")
        if stale:
            parts.append(f"{len(stale)} stale memorie(s)")
        if expired_ids:
            parts.append(f"{len(expired_ids)} memorie(s) expired")
        if not parts:
            parts.append("All memories fresh, no contradictions detected")

        return WatchResult(
            stale_memories=stale,
            contradictions=contradictions,
            expired_count=len(expired_ids),
            suggested_updates=suggested_updates,
            summary=". ".join(parts) + ".",
        )

    def get(self, key: str) -> Optional[Memory]:
        """
        Ambil memory by key. Otomatis update last_accessed dan increment access_count.
        """
        mem = self.store.get_by_key(key)
        if mem:
            mem.last_accessed = datetime.now(timezone.utc)
            mem.access_count += 1
            self.store.update(mem)
        return mem

    def refresh(self) -> Dict[str, float]:
        """
        Recalculate freshness score untuk semua active memories.
        Return dict {memory_key: new_score}.
        """
        all_memories = self.store.get_all_active()
        results = {}
        for mem in all_memories:
            new_score = self.scorer.score(mem)
            self.store.update_freshness(mem.id, new_score)
            results[mem.key] = new_score
        return results

    def report(self) -> Dict:
        """
        Generate laporan lengkap kondisi semua memories.
        """
        all_memories = self.store.get_all_active()
        now = datetime.now(timezone.utc)

        report: Dict[str, Any] = {
            "generated_at": now.isoformat(),
            "stats": self.store.stats(),
            "memories": [],
            "by_category": {},
            "alerts": [],
        }

        category_scores: Dict[str, List[float]] = {}

        for mem in all_memories:
            score = self.scorer.score(mem, now)
            days_left = self.scorer.days_until_stale(mem, self.stale_threshold)
            label = self.scorer.freshness_label(score)

            mem_data = {
                **mem.to_dict(),
                "freshness_label": label,
                "days_until_stale": days_left,
            }
            report["memories"].append(mem_data)

            # Alert kalau sudah sangat stale
            if score < self.stale_threshold:
                report["alerts"].append({
                    "type": "stale_memory",
                    "key": mem.key,
                    "value": mem.value,
                    "freshness_score": score,
                    "days_until_stale": days_left,
                    "message": f"Memory '{mem.key}' is stale (score={score:.2f}). Consider verifying.",
                })

            # Group by category
            cat = mem.category
            if cat not in report["by_category"]:
                report["by_category"][cat] = {"count": 0, "avg_freshness": 0.0, "memories": []}
                category_scores[cat] = []
            report["by_category"][cat]["count"] += 1
            report["by_category"][cat]["memories"].append(mem.key)
            category_scores[cat].append(score)

        # Hitung avg freshness per category
        for cat, scores in category_scores.items():
            if scores:
                report["by_category"][cat]["avg_freshness"] = round(
                    sum(scores) / len(scores), 3
                )

        return report

    def forget(self, key: str) -> bool:
        """
        Hapus memory by key (set status = expired).
        Return True kalau berhasil, False kalau tidak ditemukan.
        """
        mem = self.store.get_by_key(key)
        if mem:
            mem.status = MemoryStatus.EXPIRED
            mem.freshness_score = 0.0
            self.store.update(mem)
            return True
        return False

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
