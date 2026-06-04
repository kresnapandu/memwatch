from dataclasses import dataclass
from typing import List, Optional, Tuple
from enum import Enum
import re

from .store import Memory, MemoryStore


class ContradictionLevel(str, Enum):
    NONE = "none"
    POSSIBLE = "possible"       # mungkin kontradiksi, perlu review
    LIKELY = "likely"           # kemungkinan besar kontradiksi
    DEFINITE = "definite"       # pasti kontradiksi


@dataclass
class ContradictionResult:
    level: ContradictionLevel
    contradicted_memory: Optional[Memory]   # memory lama yang dicontradiksi
    new_text: str                           # teks baru yang masuk
    confidence: float                       # 0.0 - 1.0
    reason: str                             # penjelasan kenapa dianggap kontradiksi
    suggested_action: str                   # "UPDATE", "REVIEW", "IGNORE"


class ContradictionDetector:
    """
    Mendeteksi kontradiksi antara memory lama dan informasi baru.

    Tiga level deteksi (cascade dari murah ke mahal):
    1. Keyword-based — deteksi cepat tanpa LLM
    2. Semantic similarity — pakai sentence-transformers kalau tersedia
    3. Value comparison — fallback sederhana
    """

    # Pola keyword yang sering menandakan perubahan fakta
    CHANGE_KEYWORDS = [
        "now", "sekarang", "baru", "pindah", "moved", "changed", "left",
        "quit", "joined", "started", "currently", "actually", "former",
        "used to", "dulu", "sudah tidak", "tidak lagi", "berganti",
        "resign", "promoted", "demoted", "relocated", "divorced", "married",
        "new job", "new role", "new position", "switched", "transferred",
        "pindah ke", "bekerja di", "kerja di", "tinggal di", "live in",
        "work at", "work for", "working at", "working for",
    ]

    # Negation patterns yang mengindikasikan perubahan
    NEGATION_PATTERNS = [
        r"tidak lagi",
        r"no longer",
        r"\bbukan\b",
        r"\bnot\b",
        r"sudah bukan",
        r"no longer a",
        r"\bex-",
        r"\bformer\b",
        r"\bmantan\b",
        r"sudah resign",
        r"sudah keluar",
        r"sudah pindah",
    ]

    # Entity transition patterns paired with which memory categories they apply to.
    # Format: (regex, set_of_relevant_categories)
    # None means "apply to any category" (use with caution).
    ENTITY_TRANSITION_PATTERNS = [
        (r"(?:now|currently|sekarang|baru)\s+(?:work(?:ing)?|kerja|bekerja)\s+(?:at|for|di|untuk)\s+(\w+)",
         {"employment"}),
        (r"(?:moved?|pindah)\s+(?:to|ke)\s+(\w+)",
         {"location"}),
        (r"(?:joined?|bergabung)\s+(?:with|di)?\s*(\w+)",
         {"employment"}),
        (r"(?:started?\s+(?:at|working))\s+(?:at|di)?\s*(\w+)",
         {"employment"}),
        (r"(?:left|quit|resign(?:ed)?)\s+(\w+)",
         {"employment"}),
    ]

    def __init__(
        self,
        store: MemoryStore,
        use_embeddings: bool = True,
        similarity_threshold: float = 0.75,
    ):
        self.store = store
        self.use_embeddings = use_embeddings
        self.similarity_threshold = similarity_threshold
        self._encoder = None    # lazy load sentence-transformers

    def _load_encoder(self):
        """Lazy load encoder — hanya kalau use_embeddings=True dan pertama kali dipakai."""
        if self._encoder is None and self.use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                self.use_embeddings = False

    def check(self, new_text: str, category: Optional[str] = None) -> List[ContradictionResult]:
        """
        Cek apakah teks baru mengcontradiksi memory yang ada.

        Args:
            new_text: Teks baru yang masuk (bisa kalimat, paragraf, atau key=value)
            category: Kalau diketahui, hanya cek memory di kategori ini

        Returns:
            List[ContradictionResult] — bisa kosong kalau tidak ada kontradiksi
        """
        if category:
            # Strict: only check memories in this category
            candidates = self.store.get_by_category(category)
        else:
            candidates = self.store.search_similar(new_text, limit=10)
            # Augment with remaining active memories when search returns few results
            if len(candidates) < 3:
                all_active = self.store.get_all_active()
                candidate_ids = {m.id for m in candidates}
                for m in all_active:
                    if m.id not in candidate_ids:
                        candidates.append(m)

        results = []
        for memory in candidates:
            result = self._check_single(new_text, memory)
            if result.level != ContradictionLevel.NONE:
                results.append(result)

        # Sort by confidence descending
        results.sort(key=lambda r: r.confidence, reverse=True)
        return results

    def _check_single(self, new_text: str, memory: Memory) -> ContradictionResult:
        """
        Cek kontradiksi antara new_text dan satu memory.
        Cascade: keyword → semantic → value comparison
        """
        new_lower = new_text.lower()
        mem_lower = memory.value.lower()

        # Level 1: Keyword-based check
        keyword_result = self._keyword_check(new_lower, mem_lower, memory)
        if keyword_result.level in (ContradictionLevel.DEFINITE, ContradictionLevel.LIKELY):
            return keyword_result

        # Level 2: Semantic similarity
        if self.use_embeddings:
            self._load_encoder()
            if self._encoder:
                sem_result = self._semantic_check(new_text, memory)
                if sem_result.level != ContradictionLevel.NONE:
                    return sem_result

        # Level 3: Simple value comparison
        return self._value_check(new_lower, mem_lower, memory)

    def _keyword_check(
        self, new_text: str, memory_value: str, memory: Memory
    ) -> ContradictionResult:
        """
        Level 1: Fast keyword-based detection.

        Checks:
        - Direct negation of memory value in new text
        - Change keywords present alongside a different entity
        - Entity transition patterns (moved to X, now working at Y, etc.)
        """
        # --- Check 1: Direct negation of the memory value ---
        # e.g. memory = "Google", new_text = "tidak lagi di Google" or "no longer at Google"
        for pattern in self.NEGATION_PATTERNS:
            if re.search(pattern, new_text, re.IGNORECASE):
                # Is the memory value mentioned nearby?
                if memory_value in new_text or any(
                    w in new_text for w in memory_value.split() if len(w) > 3
                ):
                    return ContradictionResult(
                        level=ContradictionLevel.DEFINITE,
                        contradicted_memory=memory,
                        new_text=new_text,
                        confidence=0.92,
                        reason=f"Negation pattern found directly referencing memory value '{memory.value}'",
                        suggested_action="UPDATE",
                    )

        # --- Check 2: Entity transition patterns (category-aware) ---
        # e.g. "now working at Anthropic" when memory is "Google" (employment)
        for pattern, relevant_cats in self.ENTITY_TRANSITION_PATTERNS:
            # Skip if this transition type doesn't apply to this memory's category
            if relevant_cats and memory.category not in relevant_cats:
                continue
            match = re.search(pattern, new_text, re.IGNORECASE)
            if match:
                new_entity = match.group(1).strip().lower() if match.lastindex else ""
                mem_words = set(w.lower() for w in memory_value.split() if len(w) > 2)
                new_words = set(new_entity.split())
                # If the new entity doesn't overlap with memory value → contradiction
                if new_entity and not (mem_words & new_words):
                    return ContradictionResult(
                        level=ContradictionLevel.LIKELY,
                        contradicted_memory=memory,
                        new_text=new_text,
                        confidence=0.75,
                        reason=f"Entity transition detected: new entity '{new_entity}' differs from '{memory.value}'",
                        suggested_action="UPDATE",
                    )

        # --- Check 3: Change keywords + different context ---
        # e.g. "sekarang kerja di Anthropic" when memory has "Google"
        has_change_keyword = any(kw in new_text for kw in self.CHANGE_KEYWORDS)
        if has_change_keyword:
            mem_words = set(w.lower() for w in memory_value.split() if len(w) > 3)
            text_words = set(new_text.split())

            # Memory value not mentioned at all in new text — possible change
            if mem_words and not (mem_words & text_words):
                # Category-specific heuristics
                category_signals = {
                    "employment": ["kerja", "work", "job", "company", "kantor", "office", "bekerja"],
                    "location": ["tinggal", "live", "stay", "home", "kota", "city", "rumah"],
                    "contact": ["nomor", "phone", "email", "number", "hp", "telp"],
                }
                cat_signals = category_signals.get(memory.category, [])
                has_category_signal = any(s in new_text for s in cat_signals)

                if has_category_signal:
                    return ContradictionResult(
                        level=ContradictionLevel.LIKELY,
                        contradicted_memory=memory,
                        new_text=new_text,
                        confidence=0.65,
                        reason=f"Change keyword + category signal detected, memory value '{memory.value}' not confirmed",
                        suggested_action="REVIEW",
                    )
                else:
                    return ContradictionResult(
                        level=ContradictionLevel.POSSIBLE,
                        contradicted_memory=memory,
                        new_text=new_text,
                        confidence=0.40,
                        reason=f"Change keyword present but context is ambiguous",
                        suggested_action="REVIEW",
                    )

        return ContradictionResult(
            level=ContradictionLevel.NONE,
            contradicted_memory=None,
            new_text=new_text,
            confidence=0.0,
            reason="No keyword-based contradiction signals",
            suggested_action="IGNORE",
        )

    def _semantic_check(self, new_text: str, memory: Memory) -> ContradictionResult:
        """
        Level 2: Semantic similarity check using sentence-transformers.

        Logic:
        - Encode new_text and memory.value
        - Low cosine similarity + category-relevant context → possible contradiction
        - High similarity → confirmation (not a contradiction)
        """
        try:
            import numpy as np

            embeddings = self._encoder.encode([new_text, memory.value])
            vec_a, vec_b = embeddings[0], embeddings[1]

            # Cosine similarity
            norm_a = np.linalg.norm(vec_a)
            norm_b = np.linalg.norm(vec_b)
            if norm_a == 0 or norm_b == 0:
                return ContradictionResult(
                    level=ContradictionLevel.NONE,
                    contradicted_memory=None,
                    new_text=new_text,
                    confidence=0.0,
                    reason="Could not compute embedding similarity",
                    suggested_action="IGNORE",
                )

            similarity = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

            # High similarity → new text is about the same thing, probably confirming
            if similarity > 0.85:
                return ContradictionResult(
                    level=ContradictionLevel.NONE,
                    contradicted_memory=memory,
                    new_text=new_text,
                    confidence=0.0,
                    reason=f"High semantic similarity ({similarity:.2f}) — likely confirmation",
                    suggested_action="IGNORE",
                )

            # Low similarity but topics are related → possible contradiction
            # We check if memory value words appear somewhat in context
            mem_words = [w.lower() for w in memory.value.split() if len(w) > 3]
            text_lower = new_text.lower()
            partial_overlap = any(w in text_lower for w in mem_words)

            if similarity < 0.25 and partial_overlap:
                return ContradictionResult(
                    level=ContradictionLevel.POSSIBLE,
                    contradicted_memory=memory,
                    new_text=new_text,
                    confidence=0.50,
                    reason=f"Low semantic similarity ({similarity:.2f}) with partial topic overlap — may be a contradiction",
                    suggested_action="REVIEW",
                )

            # Medium-low similarity with change keywords already handled in level 1
            # Return NONE here — let value_check be the final word
            return ContradictionResult(
                level=ContradictionLevel.NONE,
                contradicted_memory=None,
                new_text=new_text,
                confidence=0.0,
                reason=f"Semantic similarity {similarity:.2f} — no clear contradiction",
                suggested_action="IGNORE",
            )

        except Exception:
            return ContradictionResult(
                level=ContradictionLevel.NONE,
                contradicted_memory=None,
                new_text=new_text,
                confidence=0.0,
                reason="Embedding check failed",
                suggested_action="IGNORE",
            )

    def _value_check(self, new_text: str, memory_value: str, memory: Memory) -> ContradictionResult:
        """
        Level 3: Simple value comparison fallback.
        """
        if memory_value in new_text:
            # Memory value disebutkan lagi → konfirmasi, bukan kontradiksi
            return ContradictionResult(
                level=ContradictionLevel.NONE,
                contradicted_memory=memory,
                new_text=new_text,
                confidence=0.0,
                reason="Memory value confirmed in new text",
                suggested_action="IGNORE",
            )

        return ContradictionResult(
            level=ContradictionLevel.NONE,
            contradicted_memory=None,
            new_text=new_text,
            confidence=0.0,
            reason="No contradiction detected",
            suggested_action="IGNORE",
        )
