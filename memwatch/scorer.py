from datetime import datetime, timezone
from typing import Optional, List
import math

from .store import Memory
from .ttl_config import TTLConfig


class FreshnessScorer:
    """
    Menghitung freshness score untuk setiap memory berdasarkan:
    1. Temporal decay (Ebbinghaus forgetting curve)
    2. Access frequency boost (sering diakses = lebih fresh)
    3. Category-specific half-life

    Score range: 0.0 (sangat stale) — 1.0 (sangat fresh)

    Formula dasar (dari MemoryBank paper):
        base_score = decay_factor ^ days_since_created
        access_boost = log(1 + access_count) * 0.05
        final_score = min(1.0, base_score + access_boost)
    """

    def __init__(self, ttl_config: Optional[TTLConfig] = None):
        self.ttl_config = ttl_config or TTLConfig()

    def score(self, memory: Memory, now: Optional[datetime] = None) -> float:
        """
        Hitung freshness score untuk satu memory.

        Args:
            memory: Memory object yang akan di-score
            now: Waktu referensi (default: sekarang, UTC)

        Returns:
            float: Freshness score 0.0 - 1.0
        """
        if now is None:
            now = datetime.now(timezone.utc)

        # Ensure timezone-aware comparison
        created_at = memory.created_at
        last_accessed = memory.last_accessed
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        if last_accessed.tzinfo is None:
            last_accessed = last_accessed.replace(tzinfo=timezone.utc)

        ttl = self.ttl_config.get(memory.category)

        # Hitung hari sejak created
        delta = now - created_at
        days_elapsed = max(0.0, delta.total_seconds() / 86400)

        # Temporal decay menggunakan exponential decay
        # decay_factor^days menghasilkan kurva yang mirip forgetting curve
        base_score = ttl.decay_factor ** days_elapsed

        # Access frequency boost
        # Setiap akses "merefresh" ingatan — mirip spaced repetition
        access_boost = math.log1p(memory.access_count) * 0.05

        # Recency of last access juga mempengaruhi
        days_since_access = max(0.0, (now - last_accessed).total_seconds() / 86400)
        recency_boost = 0.1 * (ttl.decay_factor ** days_since_access)

        final_score = min(1.0, base_score + access_boost + recency_boost)

        return round(final_score, 4)

    def score_batch(self, memories: List[Memory], now: Optional[datetime] = None) -> dict:
        """
        Score banyak memory sekaligus. Return dict {memory_id: score}.
        """
        if now is None:
            now = datetime.now(timezone.utc)
        return {m.id: self.score(m, now) for m in memories}

    def is_stale(self, memory: Memory, threshold: float = 0.3) -> bool:
        """
        Cek apakah memory sudah stale berdasarkan threshold.
        Default threshold 0.3 = 70% freshness sudah hilang.
        """
        return self.score(memory) < threshold

    def days_until_stale(self, memory: Memory, threshold: float = 0.3) -> float:
        """
        Estimasi berapa hari lagi memory ini akan jadi stale.
        Return 0.0 kalau sudah stale sekarang.
        """
        ttl = self.ttl_config.get(memory.category)
        current_score = self.score(memory)

        if current_score < threshold:
            return 0.0

        # Solve: decay_factor^x = threshold
        # x = log(threshold) / log(decay_factor)
        if ttl.decay_factor >= 1.0:
            return float("inf")

        days_total = math.log(threshold) / math.log(ttl.decay_factor)
        created_at = memory.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        days_elapsed = (datetime.now(timezone.utc) - created_at).total_seconds() / 86400
        remaining = max(0.0, days_total - days_elapsed)

        return round(remaining, 1)

    def freshness_label(self, score: float) -> str:
        """Human-readable label untuk score."""
        if score >= 0.8:
            return "fresh"
        elif score >= 0.5:
            return "aging"
        elif score >= 0.3:
            return "stale"
        else:
            return "expired"
