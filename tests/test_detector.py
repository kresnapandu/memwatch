import pytest

from memwatch.detector import ContradictionDetector, ContradictionLevel
from memwatch.store import Memory, MemoryStore


@pytest.fixture
def store():
    s = MemoryStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def populated_store(store):
    store.add(Memory(key="employer", value="google", category="employment"))
    store.add(Memory(key="city", value="jakarta", category="location"))
    store.add(Memory(key="role", value="software engineer", category="employment"))
    store.add(Memory(key="food", value="rendang", category="preference"))
    return store


@pytest.fixture
def detector(populated_store):
    return ContradictionDetector(populated_store, use_embeddings=False)


class TestContradictionDetector:

    def test_no_contradiction_for_unrelated_text(self, detector):
        """Teks yang tidak ada hubungannya tidak boleh trigger kontradiksi."""
        results = detector.check("The weather is nice today", category="employment")
        # Boleh ada possible, tapi tidak boleh DEFINITE atau LIKELY
        for r in results:
            assert r.level not in (ContradictionLevel.DEFINITE, ContradictionLevel.LIKELY)

    def test_change_keyword_triggers_detection(self, detector):
        """'sekarang' + konteks kerja harus trigger deteksi."""
        results = detector.check("sekarang saya bekerja di Anthropic")
        levels = [r.level for r in results if r.level != ContradictionLevel.NONE]
        assert len(levels) > 0

    def test_moved_keyword_triggers_location_check(self, detector):
        """'moved to' harus trigger deteksi untuk location."""
        results = detector.check("I moved to Surabaya last month")
        levels = [r.level for r in results if r.level != ContradictionLevel.NONE]
        assert len(levels) > 0

    def test_negation_pattern_definite_contradiction(self, detector):
        """'no longer' + mention memory value harus DEFINITE."""
        # Memory value adalah "google", teks menyebut "no longer at google"
        results = detector.check("I am no longer at google")
        definite = [r for r in results if r.level == ContradictionLevel.DEFINITE]
        assert len(definite) > 0

    def test_negation_in_bahasa(self, detector):
        """'tidak lagi' + mention memory value harus terdeteksi."""
        results = detector.check("saya tidak lagi di google")
        high_confidence = [r for r in results if r.level in (
            ContradictionLevel.DEFINITE, ContradictionLevel.LIKELY
        )]
        assert len(high_confidence) > 0

    def test_confirmation_not_contradiction(self, detector):
        """Teks yang mengkonfirmasi memory value tidak boleh dianggap kontradiksi."""
        results = detector.check("yes I still work at google")
        # "google" disebutkan langsung → seharusnya NONE atau low confidence
        definite = [r for r in results if r.level == ContradictionLevel.DEFINITE]
        assert len(definite) == 0

    def test_results_sorted_by_confidence(self, detector):
        """Hasil harus diurutkan dari confidence tertinggi."""
        results = detector.check("I moved to Bali and now work at Gojek")
        non_none = [r for r in results if r.level != ContradictionLevel.NONE]
        if len(non_none) > 1:
            for i in range(len(non_none) - 1):
                assert non_none[i].confidence >= non_none[i + 1].confidence

    def test_check_with_category_filter(self, detector):
        """Filter kategori harus membatasi search ke kategori tersebut."""
        results = detector.check(
            "I joined Tokopedia as a senior engineer",
            category="employment"
        )
        # Harusnya hanya check employment memories (employer, role)
        for r in results:
            if r.contradicted_memory:
                assert r.contradicted_memory.category == "employment"

    def test_empty_store_returns_no_contradictions(self):
        """Store kosong tidak boleh crash atau return kontradiksi."""
        empty_store = MemoryStore(":memory:")
        det = ContradictionDetector(empty_store, use_embeddings=False)
        results = det.check("I moved to Singapore")
        assert results == []
        empty_store.close()

    def test_contradiction_result_has_required_fields(self, detector):
        """Setiap ContradictionResult harus punya semua field yang dibutuhkan."""
        results = detector.check("I resigned from google and now work at Microsoft")
        for r in results:
            assert hasattr(r, "level")
            assert hasattr(r, "confidence")
            assert hasattr(r, "reason")
            assert hasattr(r, "suggested_action")
            assert hasattr(r, "new_text")
            assert 0.0 <= r.confidence <= 1.0

    def test_joined_keyword_triggers_detection(self, detector):
        """'joined' harus trigger deteksi untuk employment."""
        results = detector.check("I just joined Shopee as a backend engineer")
        non_none = [r for r in results if r.level != ContradictionLevel.NONE]
        assert len(non_none) > 0
