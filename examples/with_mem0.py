"""
Contoh penggunaan memwatch dengan mem0.
Jalankan: python examples/with_mem0.py

Catatan: Untuk production, set MEM0_API_KEY environment variable.
Tanpa mem0 terinstall, Mem0WatchedClient akan berjalan dalam standalone mode.
"""

from memwatch.integrations.mem0_adapter import Mem0WatchedClient


def main():
    print("=== memwatch + mem0 demo ===\n")

    # Inisialisasi client (akan berjalan standalone jika mem0 tidak terinstall)
    # Untuk produksi: Mem0WatchedClient(api_key="your-key")
    client = Mem0WatchedClient(watch_db=":memory:")

    # Simulate user conversation history
    print("Step 1: Adding initial memory via conversation...")
    result = client.add(
        messages=[
            {"role": "user", "content": "I work at Google as a software engineer in Jakarta"}
        ],
        user_id="user_001"
    )
    print(f"  {result['watch_result']['summary']}\n")

    # Add some structured facts
    client.watch.add("employer", "google", category="employment")
    client.watch.add("city", "jakarta", category="location")
    client.watch.add("role", "software engineer", category="employment")

    # Simulate new conversation with contradicting information
    print("Step 2: User provides updated information...")
    result = client.add(
        messages=[
            {"role": "user", "content": "By the way, I recently moved to Bandung and joined Gojek as a senior engineer"}
        ],
        user_id="user_001"
    )
    summary = result["watch_result"]
    print(f"  Summary: {summary['summary']}")
    print(f"  Contradictions found: {summary['contradictions_found']}")
    if summary["suggested_updates"]:
        print("  Suggested updates:")
        for upd in summary["suggested_updates"]:
            print(f"    - {upd['action']}: {upd['memory_key']} (was: {upd['old_value']})")

    # Search with freshness awareness
    print("\nStep 3: Search with freshness filter...")
    search_result = client.search("Where does the user work?", user_id="user_001")
    fresh = search_result.get("fresh_memories", [])
    print(f"  Fresh memories available: {len(fresh)}")
    for mem in fresh:
        print(f"    {mem['key']}: {mem['value']} (score={mem['freshness_score']:.2f})")

    client.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
