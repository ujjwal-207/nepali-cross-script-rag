#!/usr/bin/env python3
"""CLI for semi-automated candidate QA generation using Groq LLMs.

Samples diverse Nepali chunks across NRB, SEBON, and NEPSE and writes
schema-validated, corpus-grounded candidate QA pairs to data/eval/draft_qa.jsonl.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.draft_qa_generator import (
    DEFAULT_MODELS,
    generate_draft_qa_batch,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate candidate cross-script QA drafts from Nepali financial chunks."
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to processed chunks.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/draft_qa.jsonl"),
        help="Output JSONL file for candidate draft QA pairs.",
    )
    parser.add_argument(
        "--seed-eval",
        type=Path,
        default=Path("data/eval/seed_10.jsonl"),
        help="Existing human-authored seed eval file (chunks & qids excluded).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/eval/draft_qa_report.json"),
        help="Path to write generation summary JSON report.",
    )
    parser.add_argument(
        "--target-chunks",
        type=int,
        default=165,
        help="Number of diverse Nepali chunks to sample across NRB, SEBON, and NEPSE.",
    )
    parser.add_argument(
        "--questions-per-chunk",
        type=int,
        default=2,
        help="Candidate QA pairs to request per chunk.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Groq model IDs to run in parallel (one worker per model).",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=100,
        help="Minimum chunk word count for sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for stratified chunk sampling.",
    )
    args = parser.parse_args()

    summary = generate_draft_qa_batch(
        chunks_path=args.chunks,
        output_path=args.output,
        seed_eval_path=args.seed_eval,
        report_path=args.report,
        target_chunks=args.target_chunks,
        questions_per_chunk=args.questions_per_chunk,
        models=tuple(args.models),
        seed=args.seed,
        min_words=args.min_words,
        verbose=True,
    )

    print("\n=== Draft QA Generation Complete ===")
    print(f"Target chunks sampled: {summary.target_chunks}")
    print(f"Chunks processed this run: {summary.chunks_processed}")
    print(f"Chunks succeeded: {summary.chunks_succeeded} | failed: {summary.chunks_failed}")
    print(f"Draft items written this run: {summary.items_written} (rejected: {summary.items_rejected})")
    print(f"By source: {summary.by_source}")
    print(f"By question_type: {summary.by_question_type}")
    print(f"By draft_model: {summary.by_draft_model}")
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
