"""Regression tests for bugs fixed in v0.2.0."""

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

import pytest

from memwatch import MemWatch, TTLConfig
from memwatch.cli import main as cli_main
from memwatch.detector import ContradictionDetector, ContradictionLevel
from memwatch.integrations.sqlite_adapter import SQLiteWatchAdapter
from memwatch.scorer import FreshnessScorer
from memwatch.store import Memory, MemoryStatus, MemoryStore


def _age(mw: MemWatch, key: str, days: float) -> None:
    mem = mw.store.get_by_key(key)
    assert mem is not None
    mem.created_at -= timedelta(days=days)
    mem.last_accessed -= timedelta(days=days)
    mw.store.update(mem)


@pytest.fixture
def mw():
    w = MemWatch(":memory:", use_embeddings=False)
    yield w
    w.close()


# --------------------------------------------------------------------- TTL


class TestTTLIsolation:
    def test_set_half_life_does_not_leak_between_instances(self):
        a = TTLConfig()
        a.set_half_life("employment", 10)
        assert TTLConfig().get("employment").half_life_days == 180

    def test_override_half_life_recomputes_decay_factor(self):
        cfg = TTLConfig(overrides={"employment": {"half_life_days": 30}})
        assert abs(cfg.get("employment").decay_factor ** 30 - 0.5) < 1e-9

    def test_custom_category(self):
        cfg = TTLConfig()
        cfg.set_half_life("medication", 14)
        assert "medication" in cfg.categories()
        assert cfg.get("medication").half_life_days == 14
        assert TTLConfig().get("medication").half_life_days == 365  # fallback

    def test_invalid_half_life_raises(self):
        with pytest.raises(ValueError):
            TTLConfig().set_half_life("employment", 0)

    def test_unknown_override_attribute_raises(self):
        with pytest.raises(ValueError):
            TTLConfig(overrides={"employment": {"half_lyfe": 3}})


# ------------------------------------------------------------------ scorer


class TestDaysUntilStale:
    def test_consistent_with_score(self):
        scorer = FreshnessScorer()
        mem = Memory(key="k", value="v", category="employment")
        now = datetime.now(timezone.utc)
        days = scorer.days_until_stale(mem, 0.3, now)
        assert scorer.score(mem, now + timedelta(days=days - 1)) >= 0.3
        assert scorer.score(mem, now + timedelta(days=days + 1)) < 0.3

    def test_never_stale_when_access_boost_exceeds_threshold(self):
        scorer = FreshnessScorer()
        mem = Memory(key="k", value="v", category="employment", access_count=1000)
        assert scorer.days_until_stale(mem, 0.3) == float("inf")


# ------------------------------------------------------------- lifecycle


class TestLifecycle:
    def test_stale_memories_are_reported(self, mw):
        mw.add("employer", "Google", category="employment")
        _age(mw, "employer", 400)
        result = mw.check("hello")
        assert [m.key for m in result.stale_memories] == ["employer"]
        assert result.summary == "1 stale memory."

    def test_stale_memories_eventually_expire(self, mw):
        mw.add("employer", "Google", category="employment")
        _age(mw, "employer", 400)
        mw.check("hello")
        _age(mw, "employer", 600)
        result = mw.check("hello")
        assert result.expired_count == 1
        assert mw.get("employer") is None

    def test_stale_memory_visible_in_report_and_get(self, mw):
        mw.add("employer", "Google", category="employment")
        _age(mw, "employer", 400)
        report = mw.report()
        assert report["alerts"] and report["alerts"][0]["key"] == "employer"
        assert mw.get("employer") is not None

    def test_readd_resets_decay_clock(self, mw):
        mw.add("employer", "Google", category="employment")
        _age(mw, "employer", 400)
        mw.add("employer", "Anthropic", category="employment")
        mem = mw.get("employer")
        assert mem.value == "Anthropic"
        assert mem.freshness_score > 0.95
        assert mem.status == MemoryStatus.ACTIVE

    def test_readd_without_metadata_keeps_metadata(self, mw):
        mw.add("employer", "Google", metadata={"src": "onboarding"})
        mw.add("employer", "Google")
        assert mw.get("employer").metadata == {"src": "onboarding"}

    def test_invalid_thresholds_raise(self):
        with pytest.raises(ValueError):
            MemWatch(":memory:", stale_threshold=0.2, expire_threshold=0.5)

    def test_empty_key_raises(self, mw):
        with pytest.raises(ValueError):
            mw.add("", "x")

    def test_auto_update_marks_contradicted(self, mw):
        mw.add("employer", "Google", category="employment")
        mw.check("I left Google last month", auto_update=True)
        assert mw.get("employer") is None
        assert mw.store.stats()["total_contradicted"] == 1

    def test_watch_result_is_json_serializable(self, mw):
        mw.add("city", "Jakarta", category="location")
        data = mw.check("I moved to Bandung").to_dict()
        json.dumps(data)
        assert data["contradictions"][0]["new_value"] == "bandung"

    def test_concurrent_writes(self, tmp_path):
        w = MemWatch(str(tmp_path / "mw.db"), use_embeddings=False)
        errors = []

        def worker(n):
            try:
                for i in range(25):
                    w.add(f"k{n}_{i}", "v")
                    w.check("I moved to Bandung")
            except Exception as e:  # pragma: no cover - failure path
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        w.close()
        assert not errors


# --------------------------------------------------------------- detector


@pytest.fixture
def detector():
    store = MemoryStore(":memory:")
    store.add(Memory(key="employer", value="Google", category="employment"))
    store.add(Memory(key="city", value="Jakarta", category="location"))
    store.add(Memory(key="food", value="rendang", category="preference"))
    yield ContradictionDetector(store, use_embeddings=False)
    store.close()


def _levels(results):
    return {r.contradicted_memory.key: r.level for r in results}


class TestDetectorPrecision:
    def test_now_inside_know_is_not_a_change_keyword(self, detector):
        assert detector.check("I know what I want for dinner") == []

    def test_negation_in_other_clause_ignored(self, detector):
        assert "employer" not in _levels(detector.check("I'm not sure, but Google is great"))

    def test_cognitive_negation_ignored(self, detector):
        assert "employer" not in _levels(detector.check("I don't think Google is evil"))

    def test_left_entity_is_definite(self, detector):
        assert _levels(detector.check("I left Google last month"))["employer"] == ContradictionLevel.DEFINITE

    def test_quit_my_job_at_entity_is_definite(self, detector):
        assert _levels(detector.check("I quit my job at Google."))["employer"] == ContradictionLevel.DEFINITE

    def test_left_unrelated_thing_not_likely(self, detector):
        levels = _levels(detector.check("I left the house early"))
        assert ContradictionLevel.LIKELY not in levels.values()
        assert ContradictionLevel.DEFINITE not in levels.values()

    def test_dont_work_anymore(self, detector):
        r = detector.check("I don't work at Google anymore")
        assert r[0].contradicted_memory.key == "employer"
        assert r[0].level == ContradictionLevel.DEFINITE

    def test_ex_prefix(self, detector):
        assert _levels(detector.check("ex-google, now freelancing"))["employer"] == ContradictionLevel.DEFINITE

    def test_entity_skips_filler_words(self, detector):
        r = detector.check("I joined the team at Stripe")
        assert r[0].new_value == "stripe"

    def test_confirmation_with_punctuation(self, detector):
        assert "employer" not in _levels(detector.check("Yes, I still work at Google."))

    def test_indonesian_departure(self, detector):
        assert _levels(detector.check("aku sudah resign dari Google"))["employer"] == ContradictionLevel.DEFINITE

    def test_indonesian_arrival(self, detector):
        r = [x for x in detector.check("bulan lalu aku pindah ke Bandung") if x.contradicted_memory.key == "city"]
        assert r and r[0].new_value == "bandung"

    def test_specific_hit_suppresses_ambiguous_noise(self, detector):
        assert set(_levels(detector.check("I'm a former Google engineer"))) == {"employer"}

    def test_min_confidence_filter(self, detector):
        assert all(r.confidence >= 0.7 for r in detector.check("I left the house", min_confidence=0.7))

    def test_empty_text(self, detector):
        assert detector.check("   ") == []


# ------------------------------------------------------------- adapters


class TestSQLiteAdapterSafety:
    def _source(self, tmp_path):
        path = str(tmp_path / "src.db")
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE facts (k TEXT, v TEXT, category TEXT, created_at TEXT)")
        conn.execute("INSERT INTO facts VALUES ('employer','Google','employment',?)",
                     ((datetime.now(timezone.utc) - timedelta(days=500)).isoformat(),))
        conn.commit()
        conn.close()
        return path

    def test_table_name_is_quoted(self, tmp_path):
        src = self._source(tmp_path)
        with SQLiteWatchAdapter(src, str(tmp_path / "w.db"), table_name="facts; DROP TABLE facts",
                                key_column="k", value_column="v") as adapter:
            with pytest.raises(RuntimeError):
                adapter.sync()
        conn = sqlite3.connect(src)
        assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1
        conn.close()

    def test_changed_value_resets_age(self, tmp_path):
        src = self._source(tmp_path)
        with SQLiteWatchAdapter(src, str(tmp_path / "w.db"), table_name="facts",
                                key_column="k", value_column="v") as adapter:
            adapter.sync()
            assert [m.key for m in adapter.list_stale()] == ["employer"]
            conn = sqlite3.connect(src)
            conn.execute("UPDATE facts SET v='Anthropic', created_at=?",
                         (datetime.now(timezone.utc).isoformat(),))
            conn.commit()
            conn.close()
            adapter.sync()
            assert adapter.list_stale() == []


# ------------------------------------------------------------------- CLI


class TestCLI:
    def test_add_and_check_json(self, tmp_path, capsys):
        db = str(tmp_path / "cli.db")
        assert cli_main(["--db", db, "add", "city", "Jakarta", "--category", "location"]) == 0
        capsys.readouterr()
        assert cli_main(["--db", db, "check", "I moved to Bandung", "--format", "json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["suggested_updates"][0]["memory_key"] == "city"

    def test_forget_missing_returns_1(self, tmp_path):
        assert cli_main(["--db", str(tmp_path / "cli.db"), "forget", "nope"]) == 1

    def test_report_runs(self, tmp_path, capsys):
        db = str(tmp_path / "cli.db")
        cli_main(["--db", db, "add", "employer", "Google", "--category", "employment"])
        assert cli_main(["--db", db, "report"]) == 0
        assert "employer" in capsys.readouterr().out


def test_get_all_active_excludes_stale(mw):
    mw.add("employer", "Google", category="employment")
    mw.add("city", "Jakarta", category="location")
    _age(mw, "employer", 400)
    mw.refresh()
    assert [m.key for m in mw.store.get_all_active()] == ["city"]
    assert {m.key for m in mw.store.get_all_live()} == {"employer", "city"}
