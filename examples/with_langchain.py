"""
Contoh penggunaan memwatch dengan LangChain memory interface.
Jalankan: python examples/with_langchain.py

Tidak memerlukan langchain terinstall untuk menjalankan contoh ini —
WatchedMemory mengimplementasikan interface yang kompatibel.
"""

from memwatch.integrations.langchain_adapter import WatchedMemory


def simulate_conversation(memory: WatchedMemory, exchanges: list):
    """Simulate a multi-turn conversation."""
    for human, ai in exchanges:
        memory.save_context({"input": human}, {"output": ai})
        print(f"  Human: {human}")
        print(f"  AI:    {ai}")
        print()


def main():
    print("=== memwatch + LangChain Memory demo ===\n")

    # Create watched memory
    memory = WatchedMemory(watch_db=":memory:", verbose=True)

    # Seed initial known facts
    print("Seeding known facts...")
    memory.add_fact("employer", "Google", category="employment")
    memory.add_fact("city", "Bandung", category="location")
    memory.add_fact("role", "Data Scientist", category="employment")
    print("  Added: employer=Google, city=Bandung, role=Data Scientist\n")

    # Simulate conversation — turn 1: neutral
    print("--- Conversation Turn 1 ---")
    simulate_conversation(memory, [
        ("What's the weather like today?", "I don't have real-time weather data."),
    ])

    # Turn 2: user drops a contradiction
    print("--- Conversation Turn 2 (contradiction incoming) ---")
    simulate_conversation(memory, [
        (
            "Actually, I moved to Jakarta last week for a new job at Tokopedia as ML Lead",
            "That sounds exciting! Congratulations on the new role at Tokopedia."
        ),
    ])

    # Turn 3: another update
    print("--- Conversation Turn 3 ---")
    simulate_conversation(memory, [
        ("I've been learning Rust lately.", "Rust is a great choice for systems programming."),
    ])

    # Show what the memory context looks like now
    print("--- Current memory context (what gets injected into the chain) ---")
    context = memory.load_memory_variables({})
    print(context["history"])

    # Close
    memory.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
