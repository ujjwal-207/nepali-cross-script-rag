#!/usr/bin/env python3
"""Benchmark Hybrid Retrieval (BM25 + BGE-M3 via RRF) on dev.jsonl.

Evaluates Reciprocal Rank Fusion (RRF) across Devanagari, Romanized, and English
queries, saves top-25 hybrid candidates + per-retriever score provenance to
results/retrieval/hybrid_rrf_bge-m3_dev.json (ready for cross-encoder reranking), and
prints the unified BM25 vs. Dense vs. Hybrid RRF comparison table.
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
from src.retrieval.dense import DenseRetriever, load_query_embeddings
from src.retrieval.hybrid import HybridRRFRetriever

SCRIPT_FIELDS: tuple[tuple[str, str], ...] = (
    ("devanagari", "query_devanagari"),
    ("romanized", "query_romanized"),
    ("english", "query_english"),
)


def load_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate_hybrid(
    retriever: HybridRRFRetriever,
    eval_items: list[dict[str, Any]],
    query_vecs_by_script: dict[str, dict[str, Any]],
    *,
    top_k: int = 25,
    ks: tuple[int, ...] = (1, 3, 5, 10, 20),
    include_acceptable: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run Hybrid RRF across all 3 scripts and compute metrics + provenance."""
    answerable_items = [
        item
        for item in eval_items
        if item.get("evidence_mode") != "none"
        and item.get("question_type") != "unanswerable"
        and item.get("gold_chunk_ids")
    ]

    results_by_script: dict[str, dict[str, Any]] = {}
    for script_name, query_field in SCRIPT_FIELDS:
        qmap = query_vecs_by_script[script_name]
        rankings_by_qid: dict[str, list[str]] = {}
        predictions_by_qid: dict[str, list[dict[str, Any]]] = {}
        latencies_ms: list[float] = []

        for item in answerable_items:
            qid = item["qid"]
            query_text = item[query_field]
            qvec = qmap[qid]

            t0 = time.perf_counter()
            hits = retriever.retrieve_with_dense_vector(query_text, qvec, top_k=top_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            rankings_by_qid[qid] = [h.chunk_id for h in hits]
            predictions_by_qid[qid] = [
                {
                    "rank": h.rank,
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "score": round(h.score, 6),
                    "bm25_rank": h.bm25_rank,
                    "bm25_score": round(h.bm25_score, 6) if h.bm25_score is not None else None,
                    "dense_rank": h.dense_rank,
                    "dense_score": round(h.dense_score, 6) if h.dense_score is not None else None,
                }
                for h in hits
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
        avg_ms = sum(latencies_ms) / n_ans if n_ans else 0.0
        p95_ms = sorted(latencies_ms)[min(int(0.95 * n_ans), n_ans - 1)] if n_ans else 0.0

        results_by_script[script_name] = {
            "query_field": query_field,
            "metrics": metrics,
            "diagnostics": {
                "num_answerable": n_ans,
                "avg_fusion_search_ms": avg_ms,
                "p95_fusion_search_ms": p95_ms,
            },
            "predictions": predictions_by_qid,
        }

    return results_by_script


def format_comparison_table(systems: list[tuple[str, dict[str, Any]]]) -> str:
    headers = [
        "Script",
        "Retriever",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "Recall@20",
        "MRR@10",
        "nDCG@10",
    ]
    rows: list[list[str]] = []
    for script_name, _ in SCRIPT_FIELDS:
        for label, payload in systems:
            s = payload["scripts"][script_name]["metrics"]["summary"]
            rows.append(
                [
                    script_name.capitalize(),
                    label,
                    f"{s['recall@1'] * 100:.2f}%",
                    f"{s['recall@5'] * 100:.2f}%",
                    f"{s['recall@10'] * 100:.2f}%",
                    f"{s['recall@20'] * 100:.2f}%",
                    f"{s['mrr@10']:.4f}",
                    f"{s['ndcg@10']:.4f}",
                ]
            )
    return tabulate(rows, headers=headers, tablefmt="github")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Hybrid RRF (BM25 + Dense) on dev.jsonl."
    )
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/dev.jsonl"))
    parser.add_argument("--split-name", type=str, default="dev")
    parser.add_argument("--dense-model", type=str, default="bge-m3")
    parser.add_argument(
        "--embeddings-root", type=Path, default=Path("data/processed/embeddings")
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument(
        "--keep-zero-bm25",
        action="store_true",
        help="Include zero-score BM25 ties in RRF (ablation flag; off by default).",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    art_dir = args.embeddings_root / args.dense_model
    eval_items = load_eval_jsonl(args.eval_file)

    bm25 = BM25Retriever.from_jsonl(args.chunks, languages=("ne",))
    dense = DenseRetriever.from_artifacts(art_dir, args.chunks, languages=("ne",))
    query_vecs = load_query_embeddings(art_dir / f"{args.split_name}_query_embeddings.npz")

    def _build_and_save(script_aware: bool, out_file: Path) -> dict[str, Any]:
        hybrid = HybridRRFRetriever(
            bm25,
            dense,
            rrf_k=args.rrf_k,
            candidate_k=args.candidate_k,
            bm25_weight=args.bm25_weight,
            dense_weight=args.dense_weight,
            drop_zero_score_lexical=not args.keep_zero_bm25,
            script_aware=script_aware,
        )
        scripts_res = evaluate_hybrid(
            hybrid,
            eval_items,
            query_vecs,
            top_k=args.top_k,
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "retriever": (
                f"hybrid_rrf_script_aware_{args.dense_model}"
                if script_aware
                else f"hybrid_rrf_{args.dense_model}"
            ),
            "config": {
                "chunks_path": str(args.chunks),
                "eval_path": str(args.eval_file),
                "split_name": args.split_name,
                "languages": ["ne"],
                "corpus_size": hybrid.corpus_size,
                "dense_model": args.dense_model,
                "rrf_k": args.rrf_k,
                "candidate_k": args.candidate_k,
                "bm25_weight": args.bm25_weight,
                "dense_weight": args.dense_weight,
                "drop_zero_score_lexical": not args.keep_zero_bm25,
                "script_aware": script_aware,
                "top_k": args.top_k,
            },
            "scripts": scripts_res,
        }
        out_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved: {out_file}")
        return payload

    out_naive = args.output or (
        args.results_dir / f"hybrid_rrf_{args.dense_model}_{args.split_name}.json"
    )
    out_aware = (
        args.results_dir / f"hybrid_rrf_script_aware_{args.dense_model}_{args.split_name}.json"
    )
    naive_payload = _build_and_save(script_aware=False, out_file=out_naive)
    aware_payload = _build_and_save(script_aware=True, out_file=out_aware)

    # Load previous BM25 & dense baselines for side-by-side comparison
    systems: list[tuple[str, dict[str, Any]]] = []
    for label, fname in [
        ("BM25 (Okapi)", f"bm25_{args.split_name}.json"),
        ("intfloat/multilingual-e5-large", f"dense_multilingual-e5-large_{args.split_name}.json"),
        ("BAAI/bge-m3", f"dense_bge-m3_{args.split_name}.json"),
    ]:
        p = args.results_dir / fname
        if p.exists():
            systems.append((label, json.loads(p.read_text(encoding="utf-8"))))

    systems.append((f"Hybrid RRF (BM25 + {args.dense_model})", naive_payload))
    systems.append((f"Script-Aware Hybrid RRF (BM25 + {args.dense_model})", aware_payload))

    print(f"\n=== Hybrid Retrieval Comparison ({args.eval_file}) ===\n")
    print(format_comparison_table(systems))


if __name__ == "__main__":
    main()
