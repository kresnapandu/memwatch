import pytest
from memwatch.ttl_config import TTLConfig, MemoryCategory, CategoryTTL


class TestTTLConfig:

    def test_default_config_has_all_categories(self):
        """Default config harus punya semua 9 kategori."""
        config = TTLConfig()
        expected = [
            "employment", "location", "contact", "preference",
            "relationship", "skill", "belief", "fact", "general"
        ]
        for cat in expected:
            ttl = config.get(cat)
            assert ttl is not None
            assert isinstance(ttl, CategoryTTL)

    def test_fact_has_longer_half_life_than_employment(self):
        """Fact harus punya half_life lebih panjang dari employment."""
        config = TTLConfig()
        fact_ttl = config.get("fact")
        emp_ttl = config.get("employment")
        assert fact_ttl.half_life_days > emp_ttl.half_life_days

    def test_skill_has_longer_half_life_than_location(self):
        """Skill harus bertahan lebih lama dari location."""
        config = TTLConfig()
        skill = config.get("skill")
        loc = config.get("location")
        assert skill.half_life_days > loc.half_life_days

    def test_set_half_life_updates_decay_factor(self):
        """set_half_life harus update decay_factor secara konsisten."""
        config = TTLConfig()
        config.set_half_life("employment", 100)
        ttl = config.get("employment")
        assert ttl.half_life_days == 100
        # decay_factor^100 should be ~0.5
        assert abs(ttl.decay_factor ** 100 - 0.5) < 0.01

    def test_unknown_category_returns_general(self):
        """Kategori tidak dikenal harus fallback ke general."""
        config = TTLConfig()
        ttl = config.get("nonexistent_category")
        general = config.get("general")
        assert ttl.half_life_days == general.half_life_days

    def test_overrides_in_constructor(self):
        """Override di constructor harus berlaku."""
        config = TTLConfig(overrides={"employment": {"half_life_days": 30}})
        ttl = config.get("employment")
        assert ttl.half_life_days == 30

    def test_to_dict_returns_all_categories(self):
        """to_dict harus return semua kategori dengan semua fields."""
        config = TTLConfig()
        d = config.to_dict()
        assert len(d) == 9
        for cat, data in d.items():
            assert "half_life_days" in data
            assert "min_freshness" in data
            assert "decay_factor" in data
            assert "description" in data

    def test_decay_factor_between_0_and_1(self):
        """decay_factor harus antara 0 dan 1 untuk semua kategori."""
        config = TTLConfig()
        d = config.to_dict()
        for cat, data in d.items():
            assert 0 < data["decay_factor"] < 1.0, \
                f"decay_factor for '{cat}' should be between 0 and 1"

    def test_min_freshness_positive(self):
        """min_freshness harus positif untuk semua kategori."""
        config = TTLConfig()
        d = config.to_dict()
        for cat, data in d.items():
            assert data["min_freshness"] > 0, \
                f"min_freshness for '{cat}' should be positive"

    def test_memory_category_enum_values(self):
        """MemoryCategory enum harus punya semua nilai yang expected."""
        assert MemoryCategory.EMPLOYMENT == "employment"
        assert MemoryCategory.LOCATION == "location"
        assert MemoryCategory.FACT == "fact"
        assert MemoryCategory.GENERAL == "general"
