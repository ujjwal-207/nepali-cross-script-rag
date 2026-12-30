#!/usr/bin/env python3
"""CLI validator for NEPSE Cross-Script RAG evaluation JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.eval_schema import validate_jsonl_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate an evaluation JSONL file against schema and live corpus chunks."
    )
    parser.add_argument(
        "eval_file",
        type=Path,
        help="Path to the evaluation JSONL file (e.g., data/eval/seed_10.jsonl).",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to processed chunks.jsonl for corpus grounding checks.",
    )
    parser.add_argument(
        "--no-corpus",
        action="store_true",
        help="Skip corpus-grounding checks (validate schema & script rules only).",
    )
    parser.add_argument(
        "--require-verified",
        action="store_true",
        help="Fail if any item has verified_by_human=false.",
    )
    parser.add_argument(
        "--allow-english-chunks",
        action="store_true",
        help="Allow non-Nepali chunks (e.g., nrb_mp_2082_83_en) for parallel-corpus ablation only.",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Treat advisory warnings (overlap-neighbor leaks) as failures.",
    )
    args = parser.parse_args()

    chunks_path = None if args.no_corpus else args.chunks
    report = validate_jsonl_file(
        args.eval_file,
        chunks_path=chunks_path,
        require_verified=args.require_verified,
        allow_english_chunks=args.allow_english_chunks,
    )

    print(f"=== Validation Report: {args.eval_file} ===")
    print(json.dumps(report.stats, indent=2, ensure_ascii=False))

    if report.warnings:
        print(f"\nWarnings ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"  [WARN] {w}")

    if report.errors:
        print(f"\nErrors ({len(report.errors)}):")
        for e in report.errors:
            print(f"  [ERR]  {e}")
        return 1

    if args.strict_warnings and report.warnings:
        print("\nFailed due to --strict-warnings.")
        return 1

    print(f"\nPASS: {report.total_items} items validated cleanly (0 errors, {len(report.warnings)} warnings).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
