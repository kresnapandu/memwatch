# Implementation Notes — memwatch

## Key Design Decisions

### Why sqlite3 and not SQLAlchemy?

The central design constraint is **zero mandatory dependencies**. A library that adds staleness detection to an existing agent system should not force that system to pull in ORM machinery. `sqlite3` ships with Python's standard library and handles everything memwatch needs: concurrent reads, indexed lookups, full-text-like search with `LIKE`, and atomic writes via `commit()`.

The tradeoff: SQL is written by hand. This is intentional — the queries are simple enough that an ORM would add abstraction without benefit, and hand-written SQL makes the data access layer easy to audit and port.

### Why not a vector database for contradiction detection?

Vector DBs (Chroma, Pinecone, Weaviate) require network calls or local server processes. The 3-level detection cascade in `detector.py` is deliberately layered so the cheapest check (keyword matching) runs first and the most expensive (sentence-transformers embeddings) only loads when explicitly enabled with `use_embeddings=True`. In most production cases, keyword + entity-transition matching catches the 80% case without a single model call.

### Why Ebbinghaus curve and not a simpler linear decay?

Linear decay (`score = 1 - rate * days`) hits zero at a predictable time and creates a cliff. Exponential decay (`score = factor^days`) asymptotically approaches zero, meaning very old memories stay numerically nonzero — which is realistic. A 10-year-old memory about someone's birthdate might still be 50% confident. The Ebbinghaus curve (which `decay_factor^days` approximates) also has the property that memories "decay faster early, slower later," matching human forgetting patterns observed in cognitive science literature.

### Why not use an LLM for contradiction detection?

LLM calls are expensive, slow, and require API keys. A Python library that calls OpenAI on every `check()` would be unusable in high-throughput settings. The keyword + semantic + value cascade provides strong signal without LLM dependency, and the architecture leaves a clean slot for users to plug in LLM verification as a fourth level if needed.

### Why argparse and not Click?

Click is excellent but it's a dependency. `argparse` ships with Python. Given the zero-dependency philosophy for the core library, building the CLI on `argparse` keeps `pip install memwatch` dependency-free.

---

## Known Limitations in v0.1.0

**Contradiction detection is heuristic.** The keyword-based level 1 detector can produce false positives for sentences like "I used to work at Google — they're a great company" (past tense, but user is reminiscing, not announcing a change). The `confidence` score is designed to reflect this uncertainty, but callers should treat `POSSIBLE` results as advisory only.

**No multi-user isolation in the store.** `MemoryStore` is a single flat table. If your agent handles multiple users, you need to either use separate `db_path` files per user, or add a `user_id` column to the schema (a planned v0.2.0 feature).

**Concurrency.** Since v0.2.0 file databases use WAL mode and `MemoryStore` serializes access to its shared connection with an `RLock` (fetches included), so one `MemWatch` can be used from several threads. Multiple processes writing the same file still rely on SQLite's own locking.

**Embeddings are sentence-transformers only.** If you use a different embedding provider (OpenAI, Cohere, local Ollama), you'd need to subclass `ContradictionDetector` and override `_semantic_check`. This is documented as a roadmap item.

**The `search_similar` method uses LIKE, not FTS5.** SQLite's FTS5 (full-text search) extension is available on most platforms but not guaranteed. Using `LIKE` with word-boundary splitting is slower at scale. At <10k memories this is not a bottleneck.

---

## Roadmap — v0.2.0

- [ ] Multi-user support: `user_id` column in `MemoryStore`, pass to all public API methods
- [ ] FTS5 support for `search_similar` with compile-time detection
- [ ] Pluggable embedding backends (OpenAI, Cohere, Ollama) via Protocol interface
- [ ] LLM-based level 4 contradiction detection (optional, gated behind `use_llm=True`)
- [ ] `memwatch serve` — lightweight HTTP API for multi-process agent deployments
- [ ] Async API (`AsyncMemWatch`) for use in async LLM frameworks
- [ ] Memory importance scoring (recency × frequency × category weight)
- [ ] Benchmarks: throughput at 10k / 100k memories, P95 latency for `check()`
- [ ] PostgreSQL backend option for production deployments

---

## Academic References

**Ebbinghaus Forgetting Curve** — H. Ebbinghaus (1885). *Über das Gedächtnis: Untersuchungen zur experimentellen Psychologie.* The exponential decay model `R = e^(-t/S)` where R is retention and S is relative stability is the basis for `decay_factor^days_elapsed`.

**MemoryBank** — Zhong et al. (2023). *MemoryBank: Enhancing Large Language Models with Long-Term Memory.* [arXiv:2305.10250](https://arxiv.org/abs/2305.10250). The paper's memory update mechanism and Ebbinghaus-based scoring formula directly informed the `FreshnessScorer` design.

**Generative Agents** — Park et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* [arXiv:2304.03442](https://arxiv.org/abs/2304.03442). The paper's recency + importance + relevance retrieval scoring inspired the access_boost and recency_boost components.

**Spaced Repetition** — Wozniak & Gorzelanczyk (1994). The observation that memory access frequency improves retention (the `access_boost = log1p(access_count) * 0.05` term) draws from spaced repetition research in cognitive psychology.
