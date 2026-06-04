import pytest
from datetime import datetime, timezone, timedelta
from memwatch.scorer import FreshnessScorer
from memwatch.store import Memory
from memwatch.ttl_config import TTLConfig


class TestFreshnessScorer:

    def test_new_memory_has_high_freshness(self):
        """Memory baru harus punya score mendekati 1.0."""
        scorer = FreshnessScorer()
        mem = Memory(key="test", value="val", category="general")
        score = scorer.score(mem)
        assert score > 0.95

    def test_old_memory_has_lower_freshness(self):
        """Memory 2 tahun lalu harus punya score lebih rendah dari memory baru."""
        scorer = FreshnessScorer()
        old_mem = Memory(
            key="old", value="val", category="employment",
            created_at=datetime.now(timezone.utc) - timedelta(days=730),
            last_accessed=datetime.now(timezone.utc) - timedelta(days=730),
        )
        new_mem = Memory(key="new", value="val", category="employment")
        assert scorer.score(old_mem) < scorer.score(new_mem)

    def test_employment_decays_faster_than_fact(self):
        """Employment harus decay lebih cepat dari general fact."""
        scorer = FreshnessScorer()
        ref_date = datetime.now(timezone.utc) - timedelta(days=365)
        emp = Memory(key="job", value="Google", category="employment",
                     created_at=ref_date, last_accessed=ref_date)
        fact = Memory(key="bday", value="1990-01-01", category="fact",
                      created_at=ref_date, last_accessed=ref_date)
        assert scorer.score(emp) < scorer.score(fact)

    def test_frequently_accessed_memory_stays_fresher(self):
        """Memory yang sering diakses harus lebih fresh."""
        scorer = FreshnessScorer()
        ref_date = datetime.now(timezone.utc) - timedelta(days=180)
        mem_low = Memory(key="a", value="v", category="general",
                         created_at=ref_date, last_accessed=ref_date, access_count=0)
        mem_high = Memory(key="b", value="v", category="general",
                          created_at=ref_date, last_accessed=ref_date, access_count=50)
        assert scorer.score(mem_high) > scorer.score(mem_low)

    def test_is_stale_returns_true_for_old_memory(self):
        """Memory sangat lama harus dianggap stale."""
        scorer = FreshnessScorer()
        old_mem = Memory(
            key="old", value="val", category="employment",
            created_at=datetime.now(timezone.utc) - timedelta(days=1000),
            last_accessed=datetime.now(timezone.utc) - timedelta(days=1000),
        )
        assert scorer.is_stale(old_mem, threshold=0.3) is True

    def test_is_stale_returns_false_for_new_memory(self):
        """Memory baru tidak boleh dianggap stale."""
        scorer = FreshnessScorer()
        mem = Memory(key="new", value="val", category="general")
        assert scorer.is_stale(mem, threshold=0.3) is False

    def test_days_until_stale_positive_for_fresh_memory(self):
        """Memory fresh harus punya hari tersisa yang positif."""
        scorer = FreshnessScorer()
        mem = Memory(key="t", value="v", category="location")
        days = scorer.days_until_stale(mem)
        assert days > 0

    def test_days_until_stale_zero_for_stale_memory(self):
        """Memory yang sudah stale harus return 0."""
        scorer = FreshnessScorer()
        old_mem = Memory(
            key="old", value="val", category="employment",
            created_at=datetime.now(timezone.utc) - timedelta(days=1500),
            last_accessed=datetime.now(timezone.utc) - timedelta(days=1500),
        )
        days = scorer.days_until_stale(old_mem, threshold=0.3)
        assert days == 0.0

    def test_freshness_label_mapping(self):
        """Label harus sesuai dengan score range."""
        scorer = FreshnessScorer()
        assert scorer.freshness_label(0.9) == "fresh"
        assert scorer.freshness_label(0.6) == "aging"
        assert scorer.freshness_label(0.35) == "stale"
        assert scorer.freshness_label(0.05) == "expired"

    def test_custom_ttl_config_shorter_half_life(self):
        """Override half_life yang pendek harus membuat memory stale lebih cepat."""
        config = TTLConfig()
        config.set_half_life("employment", 30)  # sangat pendek — 30 hari
        scorer = FreshnessScorer(config)
        # At 3x half-life (90 days), base_score ≈ 0.125, recency_boost ≈ 0.012
        # total ≈ 0.137, well below threshold
        mem = Memory(
            key="job", value="Google", category="employment",
            created_at=datetime.now(timezone.utc) - timedelta(days=90),
            last_accessed=datetime.now(timezone.utc) - timedelta(days=90),
        )
        score = scorer.score(mem)
        assert score < 0.20  # harus sangat stale setelah 3x half-life

    def test_score_range_always_0_to_1(self):
        """Score harus selalu dalam range [0, 1]."""
        scorer = FreshnessScorer()
        for days in [0, 1, 30, 365, 1000, 5000]:
            mem = Memory(
                key="t", value="v", category="general",
                created_at=datetime.now(timezone.utc) - timedelta(days=days),
                last_accessed=datetime.now(timezone.utc) - timedelta(days=days),
            )
            score = scorer.score(mem)
            assert 0.0 <= score <= 1.0, f"Score out of range for {days} days: {score}"

    def test_score_batch_returns_all_ids(self):
        """score_batch harus return score untuk semua memory."""
        scorer = FreshnessScorer()
        memories = [
            Memory(key=f"key_{i}", value=f"val_{i}", category="general")
            for i in range(5)
        ]
        result = scorer.score_batch(memories)
        assert len(result) == 5
        for mem in memories:
            assert mem.id in result

    def test_skill_category_decays_slower_than_employment(self):
        """Skill harus decay lebih lambat dari employment."""
        scorer = FreshnessScorer()
        ref_date = datetime.now(timezone.utc) - timedelta(days=365)
        emp = Memory(key="job", value="Engineer", category="employment",
                     created_at=ref_date, last_accessed=ref_date)
        skill = Memory(key="lang", value="Python", category="skill",
                       created_at=ref_date, last_accessed=ref_date)
        assert scorer.score(skill) > scorer.score(emp)
