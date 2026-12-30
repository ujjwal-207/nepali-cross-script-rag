#!/usr/bin/env python3
"""Evaluate Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) and print full ablation table.

Loads precomputed Kaggle/Colab GPU reranker predictions from
results/retrieval/rerank_bge-reranker-v2-m3_dev.json, computes exact canonical
metrics via src.evaluation.retrieval_metrics, saves the enriched JSON artifact,
and prints the full retrieval ablation table:
  BM25 -> Dense (mE5-large, BGE-M3) -> Hybrid RRF -> Script-Aware Hybrid -> + Reranker
including latency (ms/query).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tabulate import tabulate

from src.evaluation.retrieval_metrics import evaluate_retrieval

SCRIPTS: tuple[str, ...] = ("devanagari", "romanized", "english")


def load_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _extract_latency_str(payload: dict[str, Any], script: str) -> str:
    diag = payload["scripts"][script].get("diagnostics", {})
    if "avg_rerank_ms" in diag:
        return f"+{diag['avg_rerank_ms']:.1f} (T4)"
    if "avg_fusion_search_ms" in diag:
        return f"{diag['avg_fusion_search_ms']:.2f} (CPU)"
    if "avg_faiss_search_ms" in diag:
        enc = diag.get("gpu_query_encode_ms")
        if enc is not None:
            return f"{enc + diag['avg_faiss_search_ms']:.2f} (T4+FAISS)"
        return f"{diag['avg_faiss_search_ms']:.2f} (FAISS)"
    if "avg_latency_ms" in diag:
        return f"{diag['avg_latency_ms']:.2f} (CPU)"
    return "—"


def format_ablation_table(systems: list[tuple[str, dict[str, Any]]]) -> str:
    headers = [
        "Script",
        "Retriever",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR@10",
        "nDCG@10",
        "Latency (ms/q)",
    ]
    rows: list[list[str]] = []
    for script in SCRIPTS:
        for label, payload in systems:
            s = payload["scripts"][script]["metrics"]["summary"]
            rows.append(
                [
                    script.capitalize(),
                    label,
                    f"{s['recall@1'] * 100:.2f}%",
                    f"{s['recall@5'] * 100:.2f}%",
                    f"{s['recall@10'] * 100:.2f}%",
                    f"{s['mrr@10']:.4f}",
                    f"{s['ndcg@10']:.4f}",
                    _extract_latency_str(payload, script),
                ]
            )
    return tabulate(rows, headers=headers, tablefmt="github")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-encoder reranking and print full ablation table."
    )
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/dev.jsonl"))
    parser.add_argument("--split-name", type=str, default="dev")
    parser.add_argument("--results-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument(
        "--rerank-file",
        type=Path,
        default=Path("results/retrieval/rerank_bge-reranker-v2-m3_dev.json"),
        help="Path to reranker output JSON from notebooks/02_cross_encoder_rerank.ipynb.",
    )
    parser.add_argument(
        "--strict-gold-only",
        action="store_true",
        help="Exclude acceptable_chunk_ids when scoring retrieval metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.rerank_file.exists():
        raise FileNotFoundError(
            f"Reranker file not found: {args.rerank_file}\n"
            "Run notebooks/02_cross_encoder_rerank.ipynb on Kaggle/Colab T4 GPU "
            "and place rerank_bge-reranker-v2-m3_dev.json into results/retrieval/."
        )

    eval_items = load_eval_jsonl(args.eval_file)
    include_acceptable = not args.strict_gold_only
    rerank_payload = json.loads(args.rerank_file.read_text(encoding="utf-8"))

    # Compute canonical metrics via src.evaluation.retrieval_metrics
    for script in SCRIPTS:
        preds = rerank_payload["scripts"][script]["predictions"]
        rankings_by_qid = {
            qid: [p["chunk_id"] for p in items]
            for qid, items in preds.items()
        }
        rerank_payload["scripts"][script]["metrics"] = evaluate_retrieval(
            eval_items,
            rankings_by_qid,
            ks=(1, 3, 5, 10, 20),
            mrr_k=10,
            ndcg_k=10,
            include_acceptable=include_acceptable,
        )

    args.rerank_file.write_text(
        json.dumps(rerank_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Updated canonical metrics in: {args.rerank_file}")

    systems: list[tuple[str, dict[str, Any]]] = []
    for label, fname in [
        ("BM25 (Okapi)", f"bm25_{args.split_name}.json"),
        ("Dense: mE5-large", f"dense_multilingual-e5-large_{args.split_name}.json"),
        ("Dense: BGE-M3", f"dense_bge-m3_{args.split_name}.json"),
        ("Hybrid RRF (Naive)", f"hybrid_rrf_bge-m3_{args.split_name}.json"),
        ("Hybrid RRF (Script-Aware)", f"hybrid_rrf_script_aware_bge-m3_{args.split_name}.json"),
    ]:
        p = args.results_dir / fname
        if p.exists():
            systems.append((label, json.loads(p.read_text(encoding="utf-8"))))

    systems.append(("Script-Aware Hybrid + bge-reranker-v2-m3", rerank_payload))

    print(f"\n=== Full Retrieval Ablation ({args.eval_file}) ===\n")
    print(format_ablation_table(systems))


if __name__ == "__main__":
    main()
