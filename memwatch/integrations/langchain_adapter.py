"""
Adapter untuk LangChain ConversationBufferMemory dan turunannya.

Usage:
    from memwatch.integrations.langchain_adapter import WatchedMemory

    memory = WatchedMemory(watch_db="memwatch.db")
    memory.save_context({"input": "I moved to Surabaya"}, {"output": "Noted!"})
    # memwatch deteksi kontradiksi dengan memory lama
"""

from typing import Any, Dict, List

from ..core import MemWatch


class WatchedMemory:
    """
    Drop-in replacement yang kompatibel dengan LangChain Memory interface,
    dengan staleness detection di atasnya.

    Compatible with: ConversationBufferMemory, ConversationSummaryMemory interface.
    """

    def __init__(
        self,
        watch_db: str = "memwatch.db",
        stale_threshold: float = 0.3,
        memory_key: str = "history",
        max_history: int = 10,
        verbose: bool = True,
    ):
        self.watch = MemWatch(db_path=watch_db, stale_threshold=stale_threshold)
        self.memory_key = memory_key
        self.max_history = max_history
        self.verbose = verbose
        self._history: List[Dict] = []

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        """
        Simpan context baru dan run staleness check.
        Compatible dengan LangChain Memory interface.
        """
        user_input = inputs.get("input", inputs.get("human_input", ""))
        ai_output = outputs.get("output", outputs.get("response", ""))

        # Run check terhadap input user (bukan AI output)
        if user_input:
            watch_result = self.watch.check(user_input, auto_update=True)
            if watch_result.contradictions and self.verbose:
                print(f"[memwatch] {watch_result.summary}")
                for c in watch_result.contradictions:
                    if c.contradicted_memory:
                        print(f"[memwatch]   ⚠ Contradiction: '{c.contradicted_memory.key}' "
                              f"may need updating. Reason: {c.reason}")

        # Simpan ke history
        self._history.append({
            "human": user_input,
            "ai": ai_output,
        })

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Load memory untuk inject ke chain.
        Otomatis filter stale memories dari context.
        """
        # Format history sebagai string
        recent = self._history[-self.max_history:]
        history_str = "\n".join(
            f"Human: {h['human']}\nAI: {h['ai']}"
            for h in recent
        )

        # Tambahkan fresh memories sebagai context tambahan
        self.watch.refresh()
        all_memories = self.watch.store.get_all_live()
        fresh = [
            m for m in all_memories
            if m.freshness_score >= self.watch.stale_threshold
        ]
        if fresh:
            mem_str = "\n".join(f"- {m.key}: {m.value}" for m in fresh)
            history_str += f"\n\nKnown facts (verified fresh):\n{mem_str}"

        # Add a warning about stale memories if any
        stale = [
            m for m in all_memories
            if m.freshness_score < self.watch.stale_threshold
        ]
        if stale:
            stale_warning = "\n".join(
                f"- {m.key}: '{m.value}' (may be outdated, freshness={m.freshness_score:.2f})"
                for m in stale
            )
            history_str += f"\n\nPossibly stale facts (verify before use):\n{stale_warning}"

        return {self.memory_key: history_str}

    def add_fact(self, key: str, value: str, category: str = "general") -> None:
        """
        Explicitly add a known fact to memwatch.
        Useful for seeding initial agent context.
        """
        self.watch.add(key, value, category=category, source="langchain")

    def clear(self) -> None:
        self._history.clear()

    @property
    def memory_variables(self) -> List[str]:
        return [self.memory_key]

    def close(self):
        self.watch.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
