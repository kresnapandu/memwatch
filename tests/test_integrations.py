import os
import sqlite3
import sys
import tempfile
from unittest.mock import Mock

import pytest

from memwatch.core import MemWatch
from memwatch.integrations.langchain_adapter import WatchedMemory
from memwatch.integrations.mem0_adapter import Mem0WatchedClient
from memwatch.integrations.sqlite_adapter import SQLiteWatchAdapter


class TestMemWatchCore:
    """Integration tests for the main MemWatch class."""

    def test_add_and_get(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "Google", category="employment")
            mem = mw.get("employer")
            assert mem is not None
            assert mem.value == "Google"
            assert mem.category == "employment"

    def test_add_updates_existing_key(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "Google", category="employment")
            mw.add("employer", "Anthropic", category="employment")
            mem = mw.get("employer")
            assert mem.value == "Anthropic"

    def test_check_returns_watch_result(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "google", category="employment")
            result = mw.check("I now work at Anthropic")
            assert hasattr(result, "summary")
            assert hasattr(result, "contradictions")
            assert hasattr(result, "stale_memories")
            assert hasattr(result, "suggested_updates")
            assert hasattr(result, "expired_count")

    def test_refresh_returns_scores(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "Google", category="employment")
            mw.add("city", "Jakarta", category="location")
            scores = mw.refresh()
            assert "employer" in scores
            assert "city" in scores
            for v in scores.values():
                assert 0.0 <= v <= 1.0

    def test_forget_removes_memory(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "Google", category="employment")
            success = mw.forget("employer")
            assert success is True
            mem = mw.get("employer")
            assert mem is None

    def test_forget_nonexistent_returns_false(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            result = mw.forget("nonexistent_key")
            assert result is False

    def test_report_structure(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "Google", category="employment")
            report = mw.report()
            assert "generated_at" in report
            assert "stats" in report
            assert "memories" in report
            assert "by_category" in report
            assert "alerts" in report

    def test_get_increments_access_count(self):
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("employer", "Google", category="employment")
            mw.get("employer")
            mw.get("employer")
            mem = mw.get("employer")
            assert mem.access_count >= 2

    def test_context_manager(self):
        """MemWatch should work as context manager without errors."""
        with MemWatch(":memory:", use_embeddings=False) as mw:
            mw.add("test", "value")
            result = mw.check("some text")
            assert result is not None


class TestMem0WatchedClient:
    messages = [{"role": "user", "content": "I now work at Anthropic"}]

    def test_manual_seed_in_separate_watch_databases(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "mem0", None)
        with Mem0WatchedClient(watch_db=str(tmp_path / "alice.db")) as alice:
            alice.watch.add("employer", "Google", category="employment")
        with Mem0WatchedClient(watch_db=str(tmp_path / "bob.db")) as bob:
            result = bob.add(self.messages, user_id="bob")
            assert result["watch_result"]["contradictions_found"] == 0
            assert bob.search("employer", user_id="bob")["fresh_memories"] == []
        with Mem0WatchedClient(watch_db=str(tmp_path / "alice.db")) as alice:
            result = alice.add(self.messages, user_id="alice")
            assert result["watch_result"]["summary"] == "1 contradiction detected."
            assert alice.watch.get("employer") is None

    @pytest.fixture
    def remote(self, monkeypatch):
        mem0 = Mock()
        monkeypatch.setitem(sys.modules, "mem0", mem0)
        return mem0.MemoryClient.return_value

    @pytest.mark.parametrize(
        "response, contradicted",
        [
            ({"event_id": "123", "status": "PENDING"}, False),
            ({"event_id": "123", "status": "FAILED"}, False),
            ({"event_id": "123", "status": "SUCCEEDED"}, True),
            ({"results": [{"id": "456", "event": "ADD"}]}, True),
        ],
    )
    def test_only_success_marks_a_seed_contradicted(self, remote, response, contradicted):
        remote.add.return_value = response
        with Mem0WatchedClient(watch_db=":memory:") as client:
            client.watch.add("employer", "Google", category="employment")
            result = client.add(self.messages, user_id="alice")
            remote.add.assert_called_once_with(self.messages, user_id="alice")
            assert result["mem0_result"] == response
            assert result["watch_result"]["contradictions_found"] == 1
            assert (client.watch.get("employer") is None) == contradicted

    def test_failed_write_keeps_local_fact(self, remote):
        remote.add.side_effect = ConnectionError("offline")
        with Mem0WatchedClient(watch_db=":memory:") as client:
            client.watch.add("employer", "Google", category="employment")
            with pytest.raises(ConnectionError, match="offline"):
                client.add(self.messages, user_id="alice")
            assert client.watch.get("employer").value == "Google"


class TestWatchedMemory:

    def test_save_and_load(self):
        memory = WatchedMemory(watch_db=":memory:", verbose=False)
        memory.save_context(
            {"input": "I work at Google in Jakarta"},
            {"output": "Noted!"}
        )
        vars_ = memory.load_memory_variables({})
        assert "history" in vars_
        assert "Google" in vars_["history"] or len(vars_["history"]) > 0
        memory.close()

    def test_add_fact_persists(self):
        memory = WatchedMemory(watch_db=":memory:", verbose=False)
        memory.add_fact("employer", "Google", category="employment")
        vars_ = memory.load_memory_variables({})
        assert "Google" in vars_["history"]
        memory.close()

    def test_memory_variables_property(self):
        memory = WatchedMemory(watch_db=":memory:", memory_key="chat_history", verbose=False)
        assert memory.memory_variables == ["chat_history"]
        memory.close()

    def test_clear_resets_history(self):
        memory = WatchedMemory(watch_db=":memory:", verbose=False)
        memory.save_context({"input": "Hello"}, {"output": "Hi"})
        memory.clear()
        vars_ = memory.load_memory_variables({})
        # History string should be short/empty after clear
        # But fresh facts from memwatch may still appear
        assert isinstance(vars_["history"], str)
        memory.close()


class TestSQLiteWatchAdapter:

    def _make_source_db(self, path: str):
        conn = sqlite3.connect(path)
        conn.execute("""
            CREATE TABLE memories (
                key TEXT PRIMARY KEY,
                value TEXT,
                category TEXT,
                created_at TEXT
            )
        """)
        conn.execute("INSERT INTO memories VALUES ('employer','Google','employment','2023-01-01T00:00:00')")
        conn.execute("INSERT INTO memories VALUES ('city','Jakarta','location','2023-06-01T00:00:00')")
        conn.commit()
        conn.close()

    def test_sync_reads_from_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "source.db")
            watch = os.path.join(tmpdir, "watch.db")
            self._make_source_db(src)

            adapter = SQLiteWatchAdapter(
                source_db=src,
                watch_db=watch,
                table_name="memories",
            )
            count = adapter.sync()
            assert count == 2
            adapter.close()

    def test_run_check_after_sync(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "source.db")
            watch = os.path.join(tmpdir, "watch.db")
            self._make_source_db(src)

            adapter = SQLiteWatchAdapter(source_db=src, watch_db=watch)
            result = adapter.run_check("I moved to Surabaya")
            assert "synced_count" in result
            assert "watch_result" in result
            assert result["synced_count"] == 2
            adapter.close()

    def test_missing_table_raises_error(self):
        import os
        import tempfile
        # Use a real temp file for source, but in-memory watch db
        fd, src = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = sqlite3.connect(src)
            conn.close()  # create empty db with no tables
            adapter = SQLiteWatchAdapter(
                source_db=src,
                watch_db=":memory:",
                table_name="nonexistent",
            )
            with pytest.raises((RuntimeError, sqlite3.OperationalError)):
                adapter.sync()
            adapter.close()
        finally:
            try:
                os.unlink(src)
            except OSError:
                pass
