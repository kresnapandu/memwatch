"""
CLI untuk memwatch.

Commands:
    memwatch add <key> <value> [--category <cat>]
    memwatch check "<text>"
    memwatch report [--format json|table]
    memwatch refresh
    memwatch forget <key>
    memwatch stats
"""

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .core import MemWatch


def _make_stdout_safe() -> None:
    """Hindari UnicodeEncodeError (✓, █, ═) di console/pipe non-UTF-8 (mis. Windows cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: Optional[List[str]] = None) -> int:
    _make_stdout_safe()
    parser = argparse.ArgumentParser(
        prog="memwatch",
        description="Memory staleness detection for LLM agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  memwatch add employer "Google" --category employment
  memwatch add city "Jakarta" --category location
  memwatch check "I moved to Surabaya and now work at Anthropic"
  memwatch report
  memwatch refresh
  memwatch forget employer
  memwatch stats
        """,
    )
    parser.add_argument("--version", action="version", version=f"memwatch {__version__}")
    parser.add_argument("--db", default="memwatch.db", help="Database path (default: memwatch.db)")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Freshness threshold for stale detection (default: 0.3)")

    subparsers = parser.add_subparsers(dest="command")

    # add
    add_p = subparsers.add_parser("add", help="Add or update a memory")
    add_p.add_argument("key", help="Memory key identifier (e.g. 'employer')")
    add_p.add_argument("value", help="Memory value (e.g. 'Google')")
    add_p.add_argument("--category", default="general",
                       help="Category: employment, location, contact, preference, etc.")
    add_p.add_argument("--source", default="cli", help="Source of this memory")

    # check
    check_p = subparsers.add_parser("check", help="Check new text for contradictions")
    check_p.add_argument("text", help="New text to check against stored memories")
    check_p.add_argument("--category", default=None, help="Only check memories in this category")
    check_p.add_argument("--auto-update", action="store_true",
                         help="Automatically mark contradicted memories as contradicted")
    check_p.add_argument("--min-confidence", type=float, default=0.0,
                         help="Hide contradictions below this confidence (0-1)")
    check_p.add_argument("--format", choices=["json", "text"], default="text",
                         help="Output format (default: text)")

    # report
    report_p = subparsers.add_parser("report", help="Show memory health report")
    report_p.add_argument("--format", choices=["json", "table"], default="table",
                           help="Output format (default: table)")

    # refresh
    subparsers.add_parser("refresh", help="Refresh all freshness scores")

    # forget
    forget_p = subparsers.add_parser("forget", help="Expire a memory by key")
    forget_p.add_argument("key", help="Memory key to expire")

    # stats
    subparsers.add_parser("stats", help="Show memory statistics")

    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    mw = MemWatch(
        db_path=args.db,
        stale_threshold=args.threshold,
        use_embeddings=False,  # CLI mode: no embeddings for speed
    )

    try:
        if args.command == "add":
            mem = mw.add(args.key, args.value, args.category, args.source)
            print(f"✓ Added: {mem.key} = {mem.value} [{mem.category}] (id: {mem.id[:8]})")

        elif args.command == "check":
            result = mw.check(
                args.text, args.category, args.auto_update, args.min_confidence
            )
            if args.format == "json":
                print(json.dumps(result.to_dict(), indent=2, default=str))
                return 0
            print(f"\n{result.summary}")
            if result.contradictions:
                print(f"\nContradictions found ({len(result.contradictions)}):")
                for c in result.contradictions:
                    if c.contradicted_memory:
                        print(f"  • [{c.level.value}] {c.contradicted_memory.key}: "
                              f"'{c.contradicted_memory.value}' — {c.reason}")
                        print(f"    Action: {c.suggested_action} | Confidence: {c.confidence:.0%}")
            if result.stale_memories:
                print(f"\nStale memories ({len(result.stale_memories)}):")
                for m in result.stale_memories:
                    print(f"  • {m.key}: '{m.value}' (freshness={m.freshness_score:.2f})")
            if result.expired_count:
                print(f"\n  {result.expired_count} memory/memories auto-expired.")

        elif args.command == "report":
            report = mw.report()
            if args.format == "json":
                print(json.dumps(report, indent=2, default=str))
            else:
                _print_table_report(report)

        elif args.command == "refresh":
            scores = mw.refresh()
            if not scores:
                print("No active memories to refresh.")
            else:
                print(f"Refreshed {len(scores)} memories:\n")
                for key, score in sorted(scores.items(), key=lambda x: x[1]):
                    label = mw.scorer.freshness_label(score)
                    filled = int(score * 20)
                    bar = "█" * filled + "░" * (20 - filled)
                    print(f"  {bar} {score:.2f} [{label:8}] {key}")

        elif args.command == "forget":
            success = mw.forget(args.key)
            if success:
                print(f"✓ Forgotten: {args.key}")
            else:
                print(f"✗ Not found: {args.key}")
                return 1

        elif args.command == "stats":
            stats = mw.store.stats()
            print("\n  Memory Statistics")
            print("  " + "─" * 30)
            labels = {
                "total_active": "Active memories",
                "total_stale": "Stale memories",
                "total_expired": "Expired memories",
                "total_contradicted": "Contradicted",
                "avg_freshness_score": "Avg freshness score",
                "oldest_memory_days": "Oldest memory (days)",
            }
            for k, v in stats.items():
                label = labels.get(k, k)
                if isinstance(v, float):
                    print(f"  {label:<25} {v:.2f}")
                else:
                    print(f"  {label:<25} {v}")

    finally:
        mw.close()
    return 0


def _print_table_report(report: dict):
    """Print report dalam format tabel ASCII."""
    stats = report.get("stats", {})
    ts = report.get("generated_at", "")[:19]
    print(f"\n{'═'*60}")
    print(f"  memwatch report — {ts}")
    print(f"{'═'*60}")
    print(f"  Active:        {stats.get('total_active', 0)}")
    print(f"  Stale:         {stats.get('total_stale', 0)}")
    print(f"  Expired:       {stats.get('total_expired', 0)}")
    print(f"  Contradicted:  {stats.get('total_contradicted', 0)}")
    print(f"  Avg freshness: {stats.get('avg_freshness_score', 0):.2f}")
    print(f"{'═'*60}")

    if report.get("alerts"):
        print(f"\n  ⚠  ALERTS ({len(report['alerts'])}):")
        for alert in report["alerts"]:
            print(f"    • {alert['message']}")

    memories = report.get("memories", [])
    if memories:
        print(f"\n  MEMORIES ({len(memories)}):")
        print(f"  {'KEY':<22} {'VALUE':<20} {'SCORE':>6} {'LABEL':<8} {'DAYS LEFT':>10}")
        print(f"  {'─'*72}")
        for mem in sorted(memories, key=lambda m: m["freshness_score"]):
            days = mem.get("days_until_stale", 0)
            days_str = f"{days:.0f}d" if isinstance(days, (int, float)) and days != float("inf") else "never"
            key_str = mem["key"][:21]
            val_str = str(mem["value"])[:19]
            print(
                f"  {key_str:<22} {val_str:<20} "
                f"{mem['freshness_score']:>6.2f} {mem['freshness_label']:<8} {days_str:>10}"
            )

    if report.get("by_category"):
        print("\n  BY CATEGORY:")
        for cat, data in report["by_category"].items():
            print(f"    {cat:<15} count={data['count']} avg_freshness={data['avg_freshness']:.2f}")

    print()


if __name__ == "__main__":
    sys.exit(main())
