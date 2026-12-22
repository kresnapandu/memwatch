# Changelog

## 0.2.0

### Fixed
- `TTLConfig` instances shared the module-level default `CategoryTTL` objects, so
  `set_half_life()` on one config silently changed every other config in the process.
- Memories that crossed the stale threshold were flipped to `stale` and then never
  re-scored, never reported in `WatchResult.stale_memories` / `report()["alerts"]`,
  and never auto-expired. Stale memories now stay live until they expire.
- The store's stale threshold was hard-coded to 0.3 and ignored `MemWatch(stale_threshold=...)`.
- Re-adding a key kept the old `created_at`, so a new value inherited the old value's age.
  `add()` now resets the decay clock, and no longer wipes metadata when none is passed.
- `days_until_stale` ignored the access/recency boosts and disagreed with `score()`.
- Contradiction detection:
  - keywords were substring matches (`"know"` matched `"now"`);
  - any `"not"` anywhere in the text plus a mention of the value gave a DEFINITE
    contradiction (`"I'm not sure, but Google is great"`); negation now has to precede
    the value within the same clause and skips "don't think/like/know ..." phrases;
  - `"I left Google"` / `"quit my job at Google"` were missed or misread; departure
    patterns now give DEFINITE when they name the stored value;
  - `"left the house"` produced a LIKELY employment contradiction;
  - entity capture took filler words (`"joined the team at Stripe"` → `"the"`);
  - punctuation broke matching (`"Google."` ≠ `"google"`).
- `MemoryStore` read cursors outside its lock, which failed under concurrent use.
- `SQLiteWatchAdapter` interpolated table/column names into SQL unquoted.
- CLI crashed with `UnicodeEncodeError` on non-UTF-8 consoles/pipes.

### Added
- `ContradictionResult.new_value` and `to_dict()`; `WatchResult.to_dict()`.
- `check(..., min_confidence=)`, `MemWatch(expire_threshold=, auto_update_confidence=)`.
- Custom TTL categories via `set_half_life()` / `overrides`.
- Indonesian departure/arrival phrases (`resign dari`, `pindah ke`, `sudah tidak`, ...).
- CLI: `--version`, `check --format json`, `check --min-confidence`.
- WAL mode for file databases; `MemoryStore.get_all_live()`, `get_all()`, `update_freshness_many()`.
- 38 regression tests (`tests/test_regressions.py`), including CLI and concurrency.
