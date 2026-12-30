#!/usr/bin/env python3
"""Resumable LLM-as-a-Judge Evaluator & 50-Sample Manual Validation Exporter.

Scores generated answers from ``scripts/run_rag_benchmark.py`` on:
  - Faithfulness (1–5) against the actual retrieved regulatory chunks
  - Answer Correctness (1–5) against ``gold_answer``, ``gold_answer_ne``, and ``key_facts``

Also supports exporting a stratified 50-sample CSV/JSONL sheet for human
validation (``--export-manual-50``) so you can validate LLM-as-a-judge against
your own manual ratings for human-judge agreement calibration.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.generation_metrics import (
    LLMJudge,
    aggregate_generation_metrics,
    export_manual_validation_csv,
    select_manual_validation_sample,
)


def load_chunks_map(path: Path) -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            chunks[obj["chunk_id"]] = obj
    return chunks


def load_latest_records(jsonl_path: Path) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (str(rec["qid"]), str(rec["script"]))
            if key not in latest:
                order.append(key)
            latest[key] = rec
    return [latest[k] for k in order]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable LLM-as-a-Judge over RAG benchmark outputs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to generation JSONL file produced by scripts/run_rag_benchmark.py.",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to chunks.jsonl (to reconstruct retrieved context text for faithfulness judging).",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "groq", "vercel"),
        default="gemini",
        help="Judge LLM provider (default: gemini).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Judge model name or alias.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Explicit API key or comma-separated keys for automatic 429 rotation.",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Custom environment variable name for the judge API key.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Max retries on 429/5xx errors (default: 4).",
    )
    parser.add_argument(
        "--delay-s",
        type=float,
        default=0.0,
        help="Optional sleep delay (seconds) between judge calls.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of records to judge.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-judge items that previously errored.",
    )
    parser.add_argument(
        "--export-manual-50",
        action="store_true",
        help="Export a stratified 50-sample CSV + JSONL for manual judge validation.",
    )
    parser.add_argument(
        "--manual-sample-size",
        type=int,
        default=50,
        help="Sample size for manual validation export (default: 50).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    chunks_map = load_chunks_map(args.chunks_path)
    records = load_latest_records(args.input)
    if args.limit is not None:
        records = records[: args.limit]

    judged_path = args.input.with_name(f"{args.input.stem}_judged.jsonl")
    summary_path = args.input.with_name(f"{args.input.stem}_judged_summary.json")

    existing_judged: dict[tuple[str, str], dict[str, Any]] = {}
    if judged_path.is_file():
        for rec in load_latest_records(judged_path):
            existing_judged[(str(rec["qid"]), str(rec["script"]))] = rec

    judge = LLMJudge(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        env_path=args.env_file,
        max_retries=args.max_retries,
    )

    print(
        f"Running LLM-as-a-Judge | input={args.input.name} | records={len(records)} "
        f"| already_judged={len(existing_judged)} | judge={judge.provider}:{judge.model}"
    )

    ran = 0
    skipped = 0
    errors = 0

    with judged_path.open("a", encoding="utf-8") as out_fh:
        for idx, rec in enumerate(records, start=1):
            key = (str(rec["qid"]), str(rec["script"]))
            prev = existing_judged.get(key)
            if prev is not None:
                prev_err = (prev.get("judge") or {}).get("error")
                if not prev_err or not args.retry_errors:
                    skipped += 1
                    continue

            gen = rec.get("generation", {})
            if gen.get("error"):
                # Skip judging errored generation items
                skipped += 1
                continue

            ctx_chunks = [
                chunks_map[cid]
                for cid in gen.get("retrieved_chunk_ids", [])
                if cid in chunks_map
            ]
            score = judge.evaluate(
                query=gen.get("query", ""),
                model_answer=gen.get("answer", ""),
                context_chunks=ctx_chunks,
                gold_answer=rec.get("gold_answer", ""),
                gold_answer_ne=rec.get("gold_answer_ne", ""),
                key_facts=rec.get("key_facts", []),
                is_unanswerable=bool(rec.get("expected_unanswerable")),
            )
            if score.error:
                errors += 1

            enriched = dict(rec)
            enriched["judge"] = score.to_dict()
            out_fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")
            out_fh.flush()
            existing_judged[key] = enriched
            ran += 1

            if ran % 10 == 0 or score.error or idx == len(records):
                tag = (
                    f"ERR: {score.error[:80]}"
                    if score.error
                    else f"F={score.faithfulness} C={score.answer_correctness} ({score.latency_ms:.0f}ms)"
                )
                print(
                    f"  [{idx}/{len(records)}] {rec['qid']} ({rec['script']}) -> {tag} "
                    f"| ran={ran} skipped={skipped} errs={errors}",
                    flush=True,
                )

            if args.delay_s > 0:
                time.sleep(args.delay_s)

    final_records = [
        existing_judged[(str(r["qid"]), str(r["script"]))]
        for r in records
        if (str(r["qid"]), str(r["script"])) in existing_judged
    ]
    metrics = aggregate_generation_metrics(final_records)
    summary_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_jsonl": str(args.input),
        "judged_jsonl": str(judged_path),
        "judge_provider": judge.provider,
        "judge_model": judge.model,
        "metrics": metrics,
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ov = metrics["overall"]
    print(
        f"\nJudge Summary | judged={ov.get('num_judged', 0)} "
        f"| Avg Faithfulness={ov.get('avg_faithfulness')} (>=4: {ov.get('faithful_rate_ge4')}) "
        f"| Avg Correctness={ov.get('avg_answer_correctness')} (>=4: {ov.get('correct_rate_ge4')})"
    )
    print(f"Saved judged JSONL to {judged_path}")
    print(f"Saved summary to      {summary_path}")

    if args.export_manual_50:
        sample = select_manual_validation_sample(
            final_records, sample_size=args.manual_sample_size, seed=42
        )
        csv_path = args.input.with_name(f"{args.input.stem}_manual_{len(sample)}.csv")
        export_manual_validation_csv(sample, csv_path)
        print(f"Exported stratified manual validation sheet to {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
