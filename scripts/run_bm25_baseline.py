#!/usr/bin/env python3
"""Run BM25 lexical baseline across Devanagari, Romanized, and English queries.

By default, evaluates on the development split (data/eval/dev.jsonl) against the
Nepali-only primary corpus (excluding parallel nrb_mp_2082_83_en) and
saves detailed metrics + per-query top-k rankings to results/retrieval/bm25_dev.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tabulate import tabulate

from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.retrieval.bm25 import BM25Retriever

SCRIPT_FIELDS: tuple[tuple[str, str], ...] = (
    ("devanagari", "query_devanagari"),
    ("romanized", "query_romanized"),
    ("english", "query_english"),
)


def load_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_script_eval(
    retriever: BM25Retriever,
    eval_items: list[dict[str, Any]],
    query_field: str,
    *,
    top_k: int = 20,
    ks: tuple[int, ...] = (1, 3, 5, 10, 20),
    include_acceptable: bool = True,
) -> dict[str, Any]:
    """Run BM25 retrieval for one query script field and compute metrics + diagnostics."""
    rankings_by_qid: dict[str, list[str]] = {}
    predictions_by_qid: dict[str, list[dict[str, Any]]] = {}
    latencies_ms: list[float] = []
    zero_overlap_qids: list[str] = []

    answerable_items = [
        item
        for item in eval_items
        if item.get("evidence_mode") != "none"
        and item.get("question_type") != "unanswerable"
        and item.get("gold_chunk_ids")
    ]

    for item in answerable_items:
        qid = item["qid"]
        query = item[query_field]

        t0 = time.perf_counter()
        results = retriever.retrieve(query, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        max_score = results[0].score if results else 0.0
        if max_score <= 0.0:
            zero_overlap_qids.append(qid)

        rankings_by_qid[qid] = [r.chunk_id for r in results]
        predictions_by_qid[qid] = [
            {
                "rank": r.rank,
                "chunk_id": r.chunk_id,
                "doc_id": r.doc_id,
                "score": round(r.score, 6),
            }
            for r in results
        ]

    metrics = evaluate_retrieval(
        eval_items,
        rankings_by_qid,
        ks=ks,
        mrr_k=10,
        ndcg_k=10,
        include_acceptable=include_acceptable,
    )

    n_ans = len(answerable_items)
    avg_latency_ms = sum(latencies_ms) / n_ans if n_ans else 0.0
    p95_latency_ms = (
        sorted(latencies_ms)[min(int(0.95 * n_ans), n_ans - 1)] if n_ans else 0.0
    )

    return {
        "query_field": query_field,
        "metrics": metrics,
        "diagnostics": {
            "num_answerable": n_ans,
            "zero_overlap_count": len(zero_overlap_qids),
            "zero_overlap_rate": len(zero_overlap_qids) / n_ans if n_ans else 0.0,
            "zero_overlap_qids": zero_overlap_qids,
            "avg_latency_ms": avg_latency_ms,
            "p95_latency_ms": p95_latency_ms,
        },
        "predictions": predictions_by_qid,
    }


def format_baseline_table(results_by_script: dict[str, dict[str, Any]]) -> str:
    headers = [
        "Query Script",
        "N",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "Recall@20",
        "MRR@10",
        "nDCG@10",
        "Zero-Overlap %",
        "Latency (ms/q)",
    ]
    rows: list[list[str]] = []
    for script_name, _ in SCRIPT_FIELDS:
        res = results_by_script[script_name]
        s = res["metrics"]["summary"]
        d = res["diagnostics"]
        rows.append(
            [
                script_name.capitalize(),
                str(d["num_answerable"]),
                f"{s['recall@1'] * 100:.2f}%",
                f"{s['recall@5'] * 100:.2f}%",
                f"{s['recall@10'] * 100:.2f}%",
                f"{s['recall@20'] * 100:.2f}%",
                f"{s['mrr@10']:.4f}",
                f"{s['ndcg@10']:.4f}",
                f"{d['zero_overlap_rate'] * 100:.1f}% ({d['zero_overlap_count']}/{d['num_answerable']})",
                f"{d['avg_latency_ms']:.2f}",
            ]
        )
    return tabulate(rows, headers=headers, tablefmt="github")


def format_breakdown_table(
    script_result: dict[str, Any],
    group_key: str,
) -> str:
    buckets = script_result["metrics"]["breakdowns"][group_key]
    headers = [group_key, "N", "Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]
    rows: list[list[str]] = []
    for bucket_name, payload in buckets.items():
        m = payload["metrics"]
        rows.append(
            [
                bucket_name,
                str(payload["count"]),
                f"{m['recall@1'] * 100:.2f}%",
                f"{m['recall@5'] * 100:.2f}%",
                f"{m['recall@10'] * 100:.2f}%",
                f"{m['mrr@10']:.4f}",
                f"{m['ndcg@10']:.4f}",
            ]
        )
    return tabulate(rows, headers=headers, tablefmt="github")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BM25 lexical retrieval baseline across 3 query scripts."
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to processed corpus chunks JSONL.",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/eval/dev.jsonl"),
        help="Path to evaluation split JSONL (default: dev.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/retrieval/bm25_dev.json"),
        help="Path to save JSON benchmark results.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Top-k chunks to retrieve.")
    parser.add_argument("--k1", type=float, default=1.5, help="Okapi BM25 k1 parameter.")
    parser.add_argument("--b", type=float, default=0.75, help="Okapi BM25 b parameter.")
    parser.add_argument(
        "--no-normalize-digits",
        action="store_true",
        help="Disable Devanagari-to-ASCII digit normalization.",
    )
    parser.add_argument(
        "--include-en-corpus",
        action="store_true",
        help="Include English corpus doc (nrb_mp_2082_83_en) for parallel-corpus ablation only.",
    )
    parser.add_argument(
        "--strict-gold-only",
        action="store_true",
        help="Exclude acceptable_chunk_ids when scoring retrieval metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    languages = None if args.include_en_corpus else ("ne",)
    normalize_digits = not args.no_normalize_digits
    include_acceptable = not args.strict_gold_only

    t_build = time.perf_counter()
    retriever = BM25Retriever.from_jsonl(
        args.chunks,
        languages=languages,
        k1=args.k1,
        b=args.b,
        normalize_digits=normalize_digits,
    )
    build_ms = (time.perf_counter() - t_build) * 1000.0

    eval_items = load_eval_jsonl(args.eval_file)

    results_by_script: dict[str, dict[str, Any]] = {}
    for script_name, field_name in SCRIPT_FIELDS:
        results_by_script[script_name] = run_script_eval(
            retriever,
            eval_items,
            field_name,
            top_k=args.top_k,
            ks=(1, 3, 5, 10, 20),
            include_acceptable=include_acceptable,
        )

    print(
        f"\n=== BM25 Lexical Baseline ({args.eval_file}) ===\n"
        f"Corpus: {retriever.corpus_size} chunks (languages={languages or 'ALL'}), "
        f"vocab={retriever.vocab_size}, k1={args.k1}, b={args.b}, "
        f"normalize_digits={normalize_digits}, include_acceptable={include_acceptable}, "
        f"index_build={build_ms:.1f}ms\n"
    )
    print(format_baseline_table(results_by_script))

    print("\n--- Devanagari Breakdown by Question Type ---")
    print(format_breakdown_table(results_by_script["devanagari"], "question_type"))

    print("\n--- Devanagari Breakdown by Source Authority ---")
    print(format_breakdown_table(results_by_script["devanagari"], "source_authority"))

    # Save full reproducible JSON artifact
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "retriever": "bm25_okapi",
        "config": {
            "chunks_path": str(args.chunks),
            "eval_path": str(args.eval_file),
            "languages": list(languages) if languages is not None else "all",
            "corpus_size": retriever.corpus_size,
            "vocab_size": retriever.vocab_size,
            "k1": args.k1,
            "b": args.b,
            "normalize_digits": normalize_digits,
            "include_acceptable": include_acceptable,
            "top_k": args.top_k,
            "index_build_ms": round(build_ms, 2),
        },
        "scripts": results_by_script,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved full BM25 baseline results to: {args.output}")


if __name__ == "__main__":
    main()
