#!/usr/bin/env python3
"""CLI to launch the local interactive human verification web UI.

Runs pre-triage on data/eval/draft_qa.jsonl, initializes data/eval/verified_part1.jsonl
with data/eval/seed_10.jsonl (10 already human-verified items), and starts a local
web server so you can review, edit, and approve drafts up to 150 verified items.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.review_app import ReviewStore, create_server


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch the local Human Verification & Romanized Query Review UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to processed chunks.jsonl.",
    )
    parser.add_argument(
        "--drafts",
        type=Path,
        default=Path("data/eval/draft_qa.jsonl"),
        help="Path to candidate draft_qa.jsonl.",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=Path("data/eval/seed_10.jsonl"),
        help="Path to human-verified seed_10.jsonl.",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("data/eval/review_state.json"),
        help="Path to persist review decisions.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/verified_part1.jsonl"),
        help="Path to write human-verified JSONL (seed_10 + approved drafts).",
    )
    parser.add_argument(
        "--triage-report",
        type=Path,
        default=Path("data/eval/draft_triage_report.json"),
        help="Path to write pre-triage JSON report.",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=150,
        help="Target total verified items (default: 150).",
    )
    parser.add_argument(
        "--no-include-seed",
        action="store_true",
        help="Do not include seed_10.jsonl in verified_part1.jsonl.",
    )
    parser.add_argument(
        "--triage-only",
        action="store_true",
        help="Run pre-triage and initialize verified_part1.jsonl without starting the HTTP server.",
    )
    args = parser.parse_args()

    store = ReviewStore(
        chunks_path=args.chunks,
        draft_path=args.drafts,
        seed_path=args.seed,
        state_path=args.state,
        verified_output_path=args.output,
        triage_report_path=args.triage_report,
        target_verified=args.target,
        include_seed=not args.no_include_seed,
    )

    summary = store.get_state_summary()
    print("=== Pre-Triage & Review Queue Summary ===")
    print(f"Total drafts queued: {summary['total_drafts']}")
    print(f"Triage tiers: {store.triage['by_tier']}")
    print(f"Triage flags: {store.triage['by_flag']}")
    print(
        f"Verified so far: {summary['total_verified']} / {summary['target_verified']} "
        f"({summary['seed_count']} seed + {summary['approved_drafts']} newly approved)"
    )
    print(f"Output file: {args.output}")
    print(f"Triage report: {args.triage_report}")

    if args.triage_only:
        return 0

    server = create_server(store, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"\nReview UI running at: {url}")
    print("Press Ctrl+C to stop (all decisions are auto-saved immediately).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped review server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
