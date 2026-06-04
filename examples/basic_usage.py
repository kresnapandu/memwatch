"""
Contoh penggunaan paling sederhana memwatch.
Jalankan: python examples/basic_usage.py
"""

from memwatch import MemWatch


def main():
    with MemWatch(db_path=":memory:", use_embeddings=False) as mw:  # in-memory untuk demo
        print("=== memwatch basic demo ===\n")

        # 1. Tambah beberapa memory
        mw.add("employer", "Google", category="employment")
        mw.add("city", "Jakarta", category="location")
        mw.add("role", "Software Engineer", category="employment")
        mw.add("favorite_food", "Rendang", category="preference")
        print("Added 4 memories.\n")

        # 2. Simulate info baru yang masuk dari user
        new_info = "I moved to Surabaya last month and started working at Anthropic as ML Engineer"

        print(f"New input: '{new_info}'\n")
        result = mw.check(new_info, auto_update=True)

        print(f"Result: {result.summary}")
        print(f"Contradictions found: {len(result.contradictions)}")
        for c in result.contradictions:
            if c.contradicted_memory:
                print(f"  - [{c.level.value}] '{c.contradicted_memory.key}': "
                      f"'{c.contradicted_memory.value}' → reason: {c.reason}")

        print(f"\nSuggested updates:")
        if result.suggested_updates:
            for upd in result.suggested_updates:
                print(f"  - {upd['action']}: {upd['memory_key']} "
                      f"(was: {upd['old_value']}, confidence: {upd['confidence']:.0%})")
        else:
            print("  (none)")

        # 3. Get a specific memory with access tracking
        print("\n--- Fetching 'employer' memory ---")
        mem = mw.get("employer")
        if mem:
            print(f"  key: {mem.key}, value: {mem.value}, "
                  f"freshness: {mem.freshness_score:.2f}, status: {mem.status.value}")

        # 4. Refresh all scores
        print("\n--- Refreshing all scores ---")
        scores = mw.refresh()
        for key, score in scores.items():
            label = mw.scorer.freshness_label(score)
            print(f"  {key}: {score:.3f} [{label}]")

        # 5. Full report
        print("\n--- Memory Report ---")
        report = mw.report()
        print(f"  Stats: {report['stats']}")
        for mem_data in report["memories"]:
            print(f"  {mem_data['key']:<20} {mem_data['freshness_score']:.2f} "
                  f"[{mem_data['freshness_label']}]  days_left={mem_data['days_until_stale']}")

        if report["alerts"]:
            print(f"\n  ⚠ Alerts:")
            for alert in report["alerts"]:
                print(f"    {alert['message']}")

        # 6. Forget a memory
        print("\n--- Forgetting 'favorite_food' ---")
        mw.forget("favorite_food")
        mem = mw.get("favorite_food")
        print(f"  Memory after forget: {mem}")  # Should be None


if __name__ == "__main__":
    main()
