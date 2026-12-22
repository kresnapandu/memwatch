"""
memwatch: Memory staleness detection and auto-expiry for LLM agents.

Quickstart:
    from memwatch import MemWatch

    mw = MemWatch()
    mw.add("user_works_at", "Google", category="employment")
    mw.add("user_location", "Jakarta", category="location")

    # Saat ada info baru masuk dari user
    result = mw.check("user works at Anthropic now")
    # result.stale_memories -> ["user_works_at: Google (contradicted)"]
    # result.action -> "UPDATE"
"""

from .core import MemWatch
from .detector import ContradictionDetector
from .scorer import FreshnessScorer
from .store import Memory, MemoryStore
from .ttl_config import MemoryCategory, TTLConfig

__all__ = [
    "MemWatch",
    "FreshnessScorer",
    "ContradictionDetector",
    "TTLConfig",
    "MemoryCategory",
    "Memory",
    "MemoryStore",
]
__version__ = "0.2.0"
