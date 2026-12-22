from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .detector import ContradictionDetector, ContradictionResult
from .scorer import FreshnessScorer
from .store import Memory, MemoryStatus, MemoryStore
from .ttl_config import TTLConfig


@dataclass
class WatchResult:
    """Hasil dari mw.check() — ringkasan semua yang ditemukan."""
    stale_memories: List[Memory]                # memories yang sudah stale
    contradictions: List[ContradictionResult]   # kontradiksi yang ditemukan
    expired_count: int                          # berapa yang di-expire otomatis
    suggested_updates: List[Dict]               # update yang disarankan
    summary: str                                # human-readable summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "contradictions": [c.to_dict() for c in self.contradictions],
            "stale_memories": [m.to_dict() for m in self.stale_memories],
            "expired_count": self.expired_count,
            "suggested_updates": self.suggested_updates,
        }


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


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
        expire_threshold: float = 0.1,
        auto_update_confidence: float = 0.6,
    ):
        if not 0.0 <= expire_threshold <= stale_threshold <= 1.0:
            raise ValueError(
                "Require 0 <= expire_threshold <= stale_threshold <= 1 "
                f"(got expire={expire_threshold}, stale={stale_threshold})"
            )
        self.store = MemoryStore(db_path, stale_threshold=stale_threshold)
        self.scorer = FreshnessScorer(ttl_config)
        self.detector = ContradictionDetector(self.store, use_embeddings)
        self.stale_threshold = stale_threshold
        self.expire_threshold = expire_threshold
        self.auto_expire = auto_expire
        self.auto_update_confidence = auto_update_confidence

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
        if not key or not str(key).strip():
            raise ValueError("Memory key must be a non-empty string")
        value = str(value)

        # Cek apakah key sudah ada — kalau ada, update instead of duplicate.
        # add() berarti fakta ini baru saja dinyatakan/dikonfirmasi, jadi jam
        # decay di-reset. Tanpa reset, nilai baru langsung mewarisi umur
        # nilai lama (mis. employer baru langsung "stale").
        existing = self.store.get_by_key(key)
        if existing:
            now = datetime.now(timezone.utc)
            existing.value = value
            existing.category = category
            existing.source = source
            existing.created_at = now
            existing.last_accessed = now
            existing.freshness_score = 1.0
            existing.status = MemoryStatus.ACTIVE
            if metadata is not None:
                existing.metadata = metadata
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
        min_confidence: float = 0.0,
    ) -> WatchResult:
        """
        Cek apakah teks baru mengandung kontradiksi dengan memory yang ada,
        dan refresh freshness score semua memory.

        Args:
            new_text: Informasi baru yang masuk (dari user atau environment)
            category: Filter ke kategori tertentu
            auto_update: Kalau True, memory dengan kontradiksi berconfidence
                > auto_update_confidence ditandai CONTRADICTED
            min_confidence: Abaikan kontradiksi di bawah confidence ini

        Returns:
            WatchResult: Ringkasan hasil check
        """
        # 1. Refresh semua freshness scores (active + stale)
        self.refresh()

        # 2. Deteksi kontradiksi
        contradictions = self.detector.check(new_text, category, min_confidence)

        # 3. Auto-update kalau diminta
        if auto_update:
            marker = "text:" + new_text[:200]
            for result in contradictions:
                if result.contradicted_memory and result.confidence > self.auto_update_confidence:
                    self.store.mark_contradicted(result.contradicted_memory.id, marker)

        # 4. Auto-expire kalau diaktifkan
        expired_ids: List[str] = []
        if self.auto_expire:
            expired_ids = self.store.expire_stale(threshold=self.expire_threshold)

        # 5. Stale = masih hidup tapi di bawah threshold
        stale = [
            m for m in self.store.get_all_live()
            if m.freshness_score < self.stale_threshold
        ]

        # 6. Build suggested updates
        suggested_updates = []
        for result in contradictions:
            if result.contradicted_memory:
                suggested_updates.append({
                    "action": result.suggested_action,
                    "memory_key": result.contradicted_memory.key,
                    "old_value": result.contradicted_memory.value,
                    "new_value": result.new_value,
                    "reason": result.reason,
                    "confidence": result.confidence,
                })

        # 7. Build human-readable summary
        parts = []
        if contradictions:
            parts.append(_plural(len(contradictions), "contradiction", "contradictions") + " detected")
        if stale:
            parts.append(_plural(len(stale), "stale memory", "stale memories"))
        if expired_ids:
            parts.append(_plural(len(expired_ids), "memory", "memories") + " expired")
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
        Ambil memory by key (active atau stale). Otomatis update last_accessed,
        increment access_count, dan hitung ulang freshness score.
        """
        mem = self.store.get_by_key(key)
        if mem:
            mem.last_accessed = datetime.now(timezone.utc)
            mem.access_count += 1
            mem.freshness_score = self.scorer.score(mem)
            mem.status = (
                MemoryStatus.STALE if mem.freshness_score < self.stale_threshold
                else MemoryStatus.ACTIVE
            )
            self.store.update(mem)
        return mem

    def refresh(self) -> Dict[str, float]:
        """
        Recalculate freshness score untuk semua memory hidup (active + stale).
        Return dict {memory_key: new_score}.
        """
        now = datetime.now(timezone.utc)
        memories = self.store.get_all_live()
        scores = {m.id: self.scorer.score(m, now) for m in memories}
        self.store.update_freshness_many(scores, self.stale_threshold)
        return {m.key: scores[m.id] for m in memories}

    def report(self) -> Dict:
        """
        Generate laporan lengkap kondisi semua memory hidup (active + stale).
        """
        self.refresh()
        all_memories = self.store.get_all_live()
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
            score = mem.freshness_score
            days_left = self.scorer.days_until_stale(mem, self.stale_threshold, now)
            label = self.scorer.freshness_label(score)

            mem_data = {
                **mem.to_dict(),
                "freshness_label": label,
                "days_until_stale": days_left,
            }
            report["memories"].append(mem_data)

            if score < self.stale_threshold:
                report["alerts"].append({
                    "type": "stale_memory",
                    "key": mem.key,
                    "value": mem.value,
                    "freshness_score": score,
                    "days_until_stale": days_left,
                    "message": f"Memory '{mem.key}' is stale (score={score:.2f}). Consider verifying.",
                })

            cat = mem.category
            if cat not in report["by_category"]:
                report["by_category"][cat] = {"count": 0, "avg_freshness": 0.0, "memories": []}
                category_scores[cat] = []
            report["by_category"][cat]["count"] += 1
            report["by_category"][cat]["memories"].append(mem.key)
            category_scores[cat].append(score)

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
