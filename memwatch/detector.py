import re
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from .store import Memory, MemoryStore, tokenize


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
    new_value: Optional[str] = None         # nilai baru yang terdeteksi (kalau ada)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level.value,
            "memory_key": self.contradicted_memory.key if self.contradicted_memory else None,
            "old_value": self.contradicted_memory.value if self.contradicted_memory else None,
            "new_value": self.new_value,
            "confidence": self.confidence,
            "reason": self.reason,
            "suggested_action": self.suggested_action,
        }


# Kata yang dilewati saat mengambil nama entitas setelah kata transisi:
# "joined the team at Stripe" -> "stripe", "quit my job at Google" -> "google".
_ENTITY_SKIP: FrozenSet[str] = frozenset("""
    the a an my our his her their its this that these those new old current
    as at for with to in into on of from by about di ke untuk dengan sebagai
    yang dari pada sebuah seorang saya aku gue kami kita i me we you he she
    they just recently also finally officially already still now currently
    job jobs role position team company firm startup office kantor perusahaan
    tim pekerjaan work working kerja bekerja city kota place tempat home rumah
    there here last next this month week year bulan minggu tahun ago lalu
    over out away back up down full time full-time part-time remote
""".split())

# Kata kerja "kognitif": "I don't think Google is bad" bukan negasi fakta.
_COGNITIVE: FrozenSet[str] = frozenset("""
    think know sure care like love hate mind believe understand remember
    forget want need mean say said tahu suka yakin ingat mau perlu bilang
""".split())

# Pemisah klausa: negasi dan nilai memory harus berada di klausa yang sama.
_CLAUSE_SPLIT = re.compile(
    r"[,.;:!?()\n]|\b(?:but|however|although|though|tapi|tetapi|namun|walaupun|meskipun)\b"
)

# (penanda negasi dalam bentuk token, confidence, apakah "kuat")
_NEGATION_MARKERS: List[Tuple[Tuple[str, ...], float]] = [
    (("no", "longer"), 0.92),
    (("not", "anymore"), 0.92),
    (("tidak", "lagi"), 0.92),
    (("sudah", "tidak"), 0.92),
    (("sudah", "bukan"), 0.92),
    (("bukan", "lagi"), 0.92),
    (("former",), 0.90),
    (("mantan",), 0.90),
    (("formerly",), 0.90),
    (("not",), 0.80),
    (("never",), 0.80),
    (("bukan",), 0.80),
    (("tidak",), 0.80),
    (("nggak",), 0.80),
    (("gak",), 0.80),
]
_NEGATION_WINDOW = 4
_AMBIGUOUS_REASON = "Change keyword present but context is ambiguous"   # maksimal token antara penanda negasi dan nilai memory

# Pola keluar dari entitas: kalau entitas = nilai memory → DEFINITE.
_DEPARTURE_PATTERNS: List[Tuple["re.Pattern[str]", Set[str], float]] = [
    (re.compile(r"\b(?:left|quit|quitting|leaving|resigned|resign(?:ing)?|keluar|berhenti)\b"),
     {"employment", "location"}, 0.90),
    (re.compile(r"\b(?:laid\s+off|fired|dipecat|di-phk|phk)\b"),
     {"employment"}, 0.90),
    (re.compile(r"\b(?:moved|moving|move|pindah|relocated)\s+(?:out\s+of|away\s+from|dari)\b"),
     {"location"}, 0.90),
]
_DEPARTURE_WINDOW = 6

# Pola masuk ke entitas baru: entitas berbeda dari nilai memory → LIKELY.
# (regex, kategori yang relevan, confidence, suggested_action)
_ARRIVAL_PATTERNS: List[Tuple["re.Pattern[str]", Set[str], float, str]] = [
    (re.compile(r"\b(?:now|currently|sekarang|baru|udah|sudah)\s+(?:\w+\s+)?"
                r"(?:work(?:s|ing)?|kerja|bekerja)\s+(?:at|for|di|untuk)\b"),
     {"employment"}, 0.80, "UPDATE"),
    (re.compile(r"\b(?:new\s+(?:job|role|position|gig)|pekerjaan\s+baru)\s+(?:at|with|in|di)\b"),
     {"employment"}, 0.78, "UPDATE"),
    (re.compile(r"\b(?:joined|joining|join|bergabung(?:\s+(?:dengan|di|ke))?|gabung(?:\s+(?:di|ke))?)\b"),
     {"employment"}, 0.75, "UPDATE"),
    (re.compile(r"\b(?:started|starting|start|mulai)\s+(?:at|working\s+(?:at|for)|kerja\s+di|bekerja\s+di|di)\b"),
     {"employment"}, 0.75, "UPDATE"),
    (re.compile(r"\b(?:hired\s+(?:by|at)|accepted\s+an?\s+offer\s+(?:from|at)|diterima\s+(?:kerja\s+)?di)\b"),
     {"employment"}, 0.75, "UPDATE"),
    (re.compile(r"\b(?:work(?:s|ing)?|kerja|bekerja)\s+(?:at|for|di|untuk)\b"),
     {"employment"}, 0.60, "REVIEW"),
    (re.compile(r"\b(?:moved|move|moving|relocated|relocating|relocate|pindah|pindahan)\s+(?:to|ke)\b"),
     {"location"}, 0.78, "UPDATE"),
    (re.compile(r"\b(?:now|currently|sekarang)\s+(?:\w+\s+)?(?:live|living|lives|tinggal|based|stay(?:ing)?)\s+(?:in|di|at)\b"),
     {"location"}, 0.78, "UPDATE"),
    (re.compile(r"\b(?:live|living|lives|tinggal|based)\s+(?:in|di)\b"),
     {"location"}, 0.60, "REVIEW"),
]
_ARRIVAL_WINDOW = 5

_CATEGORY_SIGNALS: Dict[str, FrozenSet[str]] = {
    "employment": frozenset("""kerja bekerja work works working job company kantor office
        employer boss hired salary gaji perusahaan career karier""".split()),
    "location": frozenset("""tinggal live lives living stay home kota city rumah moved
        pindah relocated apartment apartemen kos""".split()),
    "contact": frozenset("nomor phone email number hp telp whatsapp wa handle".split()),
    "relationship": frozenset("""married divorced wife husband girlfriend boyfriend partner
        engaged menikah cerai istri suami pacar tunangan single""".split()),
    "preference": frozenset("""like love favorite favourite prefer hate suka benci
        favorit lebih""".split()),
}


@dataclass(frozen=True)
class _TextAnalysis:
    text: str
    lower: str
    tokens: Tuple[str, ...]
    token_set: FrozenSet[str]
    clauses: Tuple[Tuple[str, ...], ...]
    change_keyword: bool
    signalled_categories: FrozenSet[str] = field(default_factory=frozenset)


def _significant(value: str) -> List[str]:
    """Token penting dari nilai memory ("PT Google Indonesia" -> semuanya > 1 huruf)."""
    toks = [t for t in tokenize(value) if len(t) > 1]
    sig = [t for t in toks if t not in _ENTITY_SKIP]
    return sig or toks


def _contains_seq(tokens: Tuple[str, ...], seq: Tuple[str, ...], start: int) -> bool:
    return tokens[start:start + len(seq)] == seq


def _window_after(lower: str, pos: int, size: int) -> List[str]:
    """Maksimal `size` token setelah posisi karakter `pos`, berhenti di batas klausa."""
    rest = lower[pos:]
    boundary = _CLAUSE_SPLIT.search(rest)
    if boundary:
        rest = rest[:boundary.start()]
    return tokenize(rest)[:size]


def _normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"n't\b", " not", t)            # don't -> do not, isn't -> is not
    t = re.sub(r"\bex-(?=\w)", "former ", t)    # ex-google -> former google
    return t


@lru_cache(maxsize=256)
def _analyze(text: str) -> _TextAnalysis:
    lower = _normalize(text)
    tokens = tuple(tokenize(lower))
    clauses = tuple(
        tuple(tokenize(c)) for c in _CLAUSE_SPLIT.split(lower) if c and c.strip()
    )
    change = bool(ContradictionDetector._CHANGE_RE.search(lower))
    token_set = frozenset(tokens)
    cats: Set[str] = set()
    for cat, signals in _CATEGORY_SIGNALS.items():
        if token_set & signals:
            cats.add(cat)
    for pattern, pcats, *_ in _ARRIVAL_PATTERNS:
        if pattern.search(lower):
            cats |= pcats
    return _TextAnalysis(
        text=text,
        lower=lower,
        tokens=tokens,
        token_set=token_set,
        clauses=clauses,
        change_keyword=change,
        signalled_categories=frozenset(cats),
    )


def _result(
    level: ContradictionLevel,
    memory: Optional[Memory],
    text: str,
    confidence: float,
    reason: str,
    action: str,
    new_value: Optional[str] = None,
) -> ContradictionResult:
    return ContradictionResult(
        level=level,
        contradicted_memory=memory,
        new_text=text,
        confidence=confidence,
        reason=reason,
        suggested_action=action,
        new_value=new_value,
    )


class ContradictionDetector:
    """
    Mendeteksi kontradiksi antara memory lama dan informasi baru.

    Tiga level deteksi (cascade dari murah ke mahal):
    1. Keyword-based — negasi, pola keluar/masuk entitas, kata kunci perubahan
    2. Semantic similarity — pakai sentence-transformers kalau tersedia
    3. Value comparison — fallback sederhana

    Semua pencocokan kata memakai batas kata (word boundary): "know" tidak
    lagi dianggap mengandung kata kunci "now", dan "google." tetap cocok
    dengan "Google".
    """

    # Pola keyword yang sering menandakan perubahan fakta
    CHANGE_KEYWORDS = [
        "now", "sekarang", "baru", "pindah", "moved", "changed", "left",
        "quit", "joined", "started", "currently", "actually", "former",
        "used to", "dulu", "sudah tidak", "tidak lagi", "berganti",
        "resign", "resigned", "promoted", "demoted", "relocated", "divorced",
        "married", "new job", "new role", "new position", "switched",
        "transferred", "no longer", "anymore", "these days", "nowadays",
    ]
    _CHANGE_RE = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in sorted(CHANGE_KEYWORDS, key=len, reverse=True)) + r")\b"
    )

    def __init__(
        self,
        store: MemoryStore,
        use_embeddings: bool = True,
        similarity_threshold: float = 0.75,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.store = store
        self.use_embeddings = use_embeddings
        self.similarity_threshold = similarity_threshold
        self.model_name = model_name
        self._encoder: Any = None    # lazy load sentence-transformers

    def _load_encoder(self):
        """Lazy load encoder — hanya kalau use_embeddings=True dan pertama kali dipakai."""
        if self._encoder is None and self.use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(self.model_name)
            except ImportError:
                self.use_embeddings = False

    def check(
        self,
        new_text: str,
        category: Optional[str] = None,
        min_confidence: float = 0.0,
    ) -> List[ContradictionResult]:
        """
        Cek apakah teks baru mengcontradiksi memory yang ada.

        Args:
            new_text: Teks baru yang masuk (bisa kalimat, paragraf, atau key=value)
            category: Kalau diketahui, hanya cek memory di kategori ini
            min_confidence: Buang hasil dengan confidence di bawah nilai ini

        Returns:
            List[ContradictionResult] — bisa kosong kalau tidak ada kontradiksi
        """
        if not new_text or not new_text.strip():
            return []

        if category:
            candidates = self.store.get_by_category(category)
        else:
            # Semua memory hidup ikut dicek: pola transisi ("moved to Bandung")
            # sering tidak menyebut nilai lama sama sekali, jadi pencarian
            # LIKE saja tidak cukup. Hasil search_similar didahulukan.
            similar = self.store.search_similar(new_text, limit=10)
            seen = {m.id for m in similar}
            candidates = similar + [
                m for m in self.store.get_all_live() if m.id not in seen
            ]

        results = []
        for memory in candidates:
            result = self._check_single(new_text, memory)
            if result.level != ContradictionLevel.NONE and result.confidence >= min_confidence:
                results.append(result)

        # Kalau teks sudah jelas merujuk memory tertentu, hasil "ambiguous"
        # untuk memory lain hanya noise ("former Google engineer" tidak
        # berarti preferensi makanan berubah).
        if any(r.level in (ContradictionLevel.DEFINITE, ContradictionLevel.LIKELY) for r in results):
            results = [r for r in results if r.reason != _AMBIGUOUS_REASON]

        results.sort(key=lambda r: r.confidence, reverse=True)
        return results

    def _check_single(self, new_text: str, memory: Memory) -> ContradictionResult:
        """
        Cek kontradiksi antara new_text dan satu memory.
        Cascade: keyword → semantic → value comparison
        """
        analysis = _analyze(new_text)

        # Level 1: Keyword-based check
        keyword_result = self._keyword_check(analysis, memory)
        if keyword_result.level in (ContradictionLevel.DEFINITE, ContradictionLevel.LIKELY):
            return keyword_result

        # Level 2: Semantic similarity
        if self.use_embeddings:
            self._load_encoder()
            if self._encoder is not None:
                sem_result = self._semantic_check(new_text, memory)
                if sem_result.level != ContradictionLevel.NONE:
                    return sem_result

        if keyword_result.level != ContradictionLevel.NONE:
            return keyword_result

        # Level 3: Simple value comparison
        return self._value_check(analysis, memory)

    # ------------------------------------------------------------------ #
    # Level 1
    # ------------------------------------------------------------------ #

    def _keyword_check(self, a: _TextAnalysis, memory: Memory) -> ContradictionResult:
        mem_tokens = _significant(memory.value)
        if not mem_tokens:
            return _result(ContradictionLevel.NONE, None, a.text, 0.0,
                           "Memory value has no comparable tokens", "IGNORE")
        mentioned = any(t in a.token_set for t in mem_tokens)

        # --- Check 1: negasi yang langsung merujuk nilai memory ---
        if mentioned:
            neg = self._negation_check(a, mem_tokens)
            if neg is not None:
                conf, marker = neg
                level = ContradictionLevel.DEFINITE if conf >= 0.9 else ContradictionLevel.LIKELY
                return _result(level, memory, a.text, conf,
                               f"Negation '{marker}' directly references memory value '{memory.value}'",
                               "UPDATE")

        # --- Check 2: keluar dari entitas lama (left / quit / resigned from X) ---
        if mentioned:
            for pattern, cats, conf in _DEPARTURE_PATTERNS:
                if memory.category not in cats and memory.category != "general":
                    continue
                for m in pattern.finditer(a.lower):
                    window = _window_after(a.lower, m.end(), _DEPARTURE_WINDOW)
                    if any(t in window for t in mem_tokens):
                        return _result(ContradictionLevel.DEFINITE, memory, a.text, conf,
                                       f"Departure '{m.group(0)}' from memory value '{memory.value}'",
                                       "UPDATE")

        # --- Check 3: masuk ke entitas baru (moved to X / now working at Y) ---
        for pattern, cats, conf, action in _ARRIVAL_PATTERNS:
            if memory.category not in cats:
                continue
            for m in pattern.finditer(a.lower):
                entity = self._extract_entity(a, m.end())
                if not entity:
                    continue
                if entity in mem_tokens:
                    break  # menyebut nilai yang sama → konfirmasi, bukan kontradiksi
                level = ContradictionLevel.LIKELY
                return _result(level, memory, a.text, conf,
                               f"Entity transition: '{m.group(0)} {entity}' differs from '{memory.value}'",
                               action, new_value=entity)

        # --- Check 4: kata kunci perubahan + konteks kategori ---
        if a.change_keyword and not mentioned:
            if memory.category in a.signalled_categories:
                return _result(ContradictionLevel.LIKELY, memory, a.text, 0.65,
                               f"Change keyword + {memory.category} signal; '{memory.value}' not confirmed",
                               "REVIEW")
            if not a.signalled_categories:
                return _result(ContradictionLevel.POSSIBLE, memory, a.text, 0.40,
                               _AMBIGUOUS_REASON, "REVIEW")

        return _result(ContradictionLevel.NONE, None, a.text, 0.0,
                       "No keyword-based contradiction signals", "IGNORE")

    @staticmethod
    def _negation_check(a: _TextAnalysis, mem_tokens: List[str]) -> Optional[Tuple[float, str]]:
        """Cari penanda negasi ≤ _NEGATION_WINDOW token sebelum nilai memory, dalam satu klausa."""
        mem_set = set(mem_tokens)
        best: Optional[Tuple[float, str]] = None
        for clause in a.clauses:
            positions = [i for i, t in enumerate(clause) if t in mem_set]
            if not positions:
                continue
            has_anymore = bool({"anymore", "lagi"} & set(clause)) or any(
                _contains_seq(clause, ("any", "more"), k) for k in range(len(clause))
            )
            for i in range(len(clause)):
                for marker, conf in _NEGATION_MARKERS:
                    if not _contains_seq(clause, marker, i):
                        continue
                    end = i + len(marker)
                    for p in positions:
                        gap = clause[end:p]
                        if p < end or len(gap) > _NEGATION_WINDOW:
                            continue
                        if set(gap) & _COGNITIVE:
                            continue  # "don't think google is bad"
                        c = max(conf, 0.92) if has_anymore else conf
                        if best is None or c > best[0]:
                            best = (c, " ".join(marker))
        return best

    @staticmethod
    def _extract_entity(a: _TextAnalysis, pos: int) -> str:
        for tok in _window_after(a.lower, pos, _ARRIVAL_WINDOW):
            if tok not in _ENTITY_SKIP and len(tok) > 1 and not tok.isdigit():
                return tok
        return ""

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

            assert self._encoder is not None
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

    # ------------------------------------------------------------------ #
    # Level 3
    # ------------------------------------------------------------------ #

    def _value_check(self, a: _TextAnalysis, memory: Memory) -> ContradictionResult:
        """Level 3: nilai memory disebut lagi → konfirmasi, bukan kontradiksi."""
        mem_tokens = _significant(memory.value)
        if mem_tokens and all(t in a.token_set for t in mem_tokens):
            return _result(ContradictionLevel.NONE, memory, a.text, 0.0,
                           "Memory value confirmed in new text", "IGNORE")
        return _result(ContradictionLevel.NONE, None, a.text, 0.0,
                       "No contradiction detected", "IGNORE")
