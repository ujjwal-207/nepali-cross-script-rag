#!/usr/bin/env python3
"""Query Normalization (Romanized Nepali -> Devanagari) & Retrieval Evaluation.

Pipeline:
  1. Normalizes Romanized Nepali queries in ``data/eval/dev.jsonl`` to Devanagari
     using Groq ``llama-3.1-8b-instant`` (cached to
     ``results/retrieval/normalized_queries_llama-3.1-8b-instant_dev.json``).
  2. Immediately evaluates local **BM25** on the normalized Devanagari queries
     (saved to ``results/retrieval/bm25_norm_romanized_dev.json``).
  3. If GPU notebook outputs from ``notebooks/03_query_norm_retrieval.ipynb``
     exist at ``results/retrieval/norm_romanized_bge-m3_rerank_dev.json``,
     computes canonical metrics via ``src.evaluation.retrieval_metrics`` for
     Norm+Dense (BGE-M3), Norm+Hybrid RRF, and Norm+Hybrid+bge-reranker-v2-m3,
     and prints the full Romanized query normalization ablation table vs. raw baselines.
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
from src.retrieval.query_normalizer import DEFAULT_GROQ_MODEL, GroqQueryNormalizer


def load_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(p * len(sorted_vals)), len(sorted_vals) - 1)
    return sorted_vals[idx]


def _build_norm_payload(model: str, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vals = list(records.values())
    total = len(vals)
    lat_sorted = sorted(float(r["latency_ms"]) for r in vals)
    p_tok = sum(int(r.get("prompt_tokens", 0)) for r in vals)
    c_tok = sum(int(r.get("completion_tokens", 0)) for r in vals)
    num_errors = sum(1 for r in vals if r.get("error"))
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "num_queries": total,
        "num_errors": num_errors,
        "diagnostics": {
            "avg_norm_ms": round(sum(lat_sorted) / total, 2) if total else 0.0,
            "p50_norm_ms": round(_percentile(lat_sorted, 0.50), 2),
            "p95_norm_ms": round(_percentile(lat_sorted, 0.95), 2),
            "total_prompt_tokens": p_tok,
            "total_completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "queries": records,
    }


def normalize_dev_queries(
    eval_items: list[dict[str, Any]],
    *,
    model: str,
    out_path: Path,
    force_refresh: bool = False,
    throttle_s: float = 0.15,
) -> dict[str, Any]:
    """Normalize all Romanized queries via Groq with incremental checkpointing & resume."""
    records: dict[str, dict[str, Any]] = {}
    if out_path.exists() and not force_refresh:
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        cached_queries = cached.get("queries", {})
        if len(cached_queries) == len(eval_items) and all(
            it["qid"] in cached_queries for it in eval_items
        ):
            print(f"Reusing cached normalized queries from: {out_path}")
            return cached
        records.update(cached_queries)
        print(
            f"Resuming normalization from {out_path} ({len(records)}/{len(eval_items)} done)",
            flush=True,
        )

    normalizer = GroqQueryNormalizer(model=model, fallback_on_error=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(eval_items)
    newly_done = 0

    for idx, item in enumerate(eval_items, start=1):
        qid = item["qid"]
        if qid in records:
            continue
        rom_q = item["query_romanized"]
        res = normalizer.normalize(rom_q)

        records[qid] = {
            "qid": qid,
            "query_romanized": rom_q,
            "normalized_devanagari": res.normalized_query,
            "gold_devanagari": item.get("query_devanagari", ""),
            "was_normalized": res.was_normalized,
            "latency_ms": res.latency_ms,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "error": res.error,
        }
        newly_done += 1
        if len(records) % 10 == 0 or len(records) == total:
            payload = _build_norm_payload(model, records)
            out_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"  Normalized {len(records)}/{total} queries (last latency={res.latency_ms:.0f} ms)",
                flush=True,
            )
        if throttle_s > 0 and idx < total:
            time.sleep(throttle_s)

    payload = _build_norm_payload(model, records)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved normalized queries to: {out_path} (newly normalized: {newly_done})")
    return payload


def evaluate_bm25_on_normalized(
    eval_items: list[dict[str, Any]],
    norm_payload: dict[str, Any],
    *,
    chunks_path: Path,
    top_k: int = 100,
    include_acceptable: bool = True,
    out_path: Path,
) -> dict[str, Any]:
    """Run local BM25 on normalized Devanagari queries and save canonical metrics."""
    bm25 = BM25Retriever.from_jsonl(chunks_path, languages=("ne",))
    answerable_items = [
        item
        for item in eval_items
        if item.get("evidence_mode") != "none"
        and item.get("question_type") != "unanswerable"
        and item.get("gold_chunk_ids")
    ]

    rankings_by_qid: dict[str, list[str]] = {}
    predictions_by_qid: dict[str, list[dict[str, Any]]] = {}
    latencies_ms: list[float] = []
    zero_hit_queries = 0

    for item in answerable_items:
        qid = item["qid"]
        q_norm = norm_payload["queries"][qid]["normalized_devanagari"]
        t0 = time.perf_counter()
        hits = bm25.retrieve(q_norm, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if not hits or hits[0].score <= 0.0:
            zero_hit_queries += 1

        rankings_by_qid[qid] = [h.chunk_id for h in hits]
        predictions_by_qid[qid] = [
            {
                "rank": h.rank,
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "score": round(h.score, 6),
            }
            for h in hits[:25]
        ]

    metrics = evaluate_retrieval(
        eval_items,
        rankings_by_qid,
        ks=(1, 3, 5, 10, 20),
        mrr_k=10,
        ndcg_k=10,
        include_acceptable=include_acceptable,
    )
    lat_sorted = sorted(latencies_ms)
    n = len(lat_sorted)
    payload: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "retriever": "bm25_norm_romanized",
        "config": {
            "chunks_path": str(chunks_path),
            "corpus_size": bm25.corpus_size,
            "normalizer_model": norm_payload["model"],
            "top_k": top_k,
        },
        "diagnostics": {
            "num_answerable": n,
            "zero_hit_queries": zero_hit_queries,
            "avg_bm25_ms": round(sum(lat_sorted) / n, 2) if n else 0.0,
            "avg_norm_ms": norm_payload["diagnostics"]["avg_norm_ms"],
        },
        "metrics": metrics,
        "predictions": predictions_by_qid,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved normalized BM25 results to: {out_path}")
    return payload


def score_gpu_norm_results(
    eval_items: list[dict[str, Any]],
    gpu_path: Path,
    *,
    include_acceptable: bool = True,
) -> dict[str, Any]:
    """Compute canonical retrieval metrics on Kaggle/Colab GPU predictions."""
    payload = json.loads(gpu_path.read_text(encoding="utf-8"))
    for stage_key, stage_data in payload["stages"].items():
        preds = stage_data["predictions"]
        rankings_by_qid = {
            qid: [p["chunk_id"] for p in items]
            for qid, items in preds.items()
        }
        stage_data["metrics"] = evaluate_retrieval(
            eval_items,
            rankings_by_qid,
            ks=(1, 3, 5, 10, 20),
            mrr_k=10,
            ndcg_k=10,
            include_acceptable=include_acceptable,
        )
    gpu_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated canonical metrics in: {gpu_path}")
    return payload


def print_romanized_comparison_table(
    results_dir: Path,
    split_name: str,
    bm25_norm: dict[str, Any],
    norm_payload: dict[str, Any],
    gpu_norm: dict[str, Any] | None,
) -> None:
    headers = [
        "Romanized Pipeline",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR@10",
        "nDCG@10",
        "Latency (ms/q)",
    ]
    rows: list[list[str]] = []

    def _add_row(label: str, summary: dict[str, float], latency: str) -> None:
        rows.append(
            [
                label,
                f"{summary['recall@1'] * 100:.2f}%",
                f"{summary['recall@5'] * 100:.2f}%",
                f"{summary['recall@10'] * 100:.2f}%",
                f"{summary['mrr@10']:.4f}",
                f"{summary['ndcg@10']:.4f}",
                latency,
            ]
        )

    # Raw Romanized baselines (Days 13-16)
    for label, fname, lat_key in [
        ("Raw: BM25 (Okapi)", f"bm25_{split_name}.json", "avg_latency_ms"),
        ("Raw: Dense BGE-M3", f"dense_bge-m3_{split_name}.json", "avg_faiss_search_ms"),
        ("Raw: Script-Aware Hybrid RRF", f"hybrid_rrf_script_aware_bge-m3_{split_name}.json", "avg_fusion_search_ms"),
        ("Raw: Hybrid + bge-reranker-v2-m3", f"rerank_bge-reranker-v2-m3_{split_name}.json", "avg_rerank_ms"),
    ]:
        p = results_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            s = data["scripts"]["romanized"]["metrics"]["summary"]
            diag = data["scripts"]["romanized"].get("diagnostics", {})
            val = diag.get(lat_key)
            lat_str = f"{val:.1f}" if isinstance(val, (int, float)) else "—"
            if lat_key == "avg_rerank_ms" and isinstance(val, (int, float)):
                lat_str = f"+{val:.1f} (T4)"
            _add_row(label, s, lat_str)

    # Normalized Romanized
    avg_norm = norm_payload["diagnostics"]["avg_norm_ms"]
    avg_bm25 = bm25_norm["diagnostics"]["avg_bm25_ms"]
    model_short = norm_payload["model"].split("/")[-1]
    _add_row(
        f"Norm ({model_short}) + BM25",
        bm25_norm["metrics"]["summary"],
        f"{avg_norm:.0f} (Groq) + {avg_bm25:.1f}",
    )

    if gpu_norm is not None:
        stage_labels = [
            ("dense_bge_m3", "Norm + Dense BGE-M3"),
            ("hybrid_rrf", "Norm + Hybrid RRF (BM25 + BGE-M3)"),
            ("hybrid_rrf_rerank", "Norm + Hybrid RRF + bge-reranker-v2-m3"),
        ]
        for key, label in stage_labels:
            if key in gpu_norm["stages"]:
                st = gpu_norm["stages"][key]
                s = st["metrics"]["summary"]
                d = st.get("diagnostics", {})
                extra = d.get("avg_stage_ms")
                lat_str = (
                    f"{avg_norm:.0f} (Groq) + {extra:.1f}"
                    if isinstance(extra, (int, float))
                    else f"{avg_norm:.0f} (Groq)"
                )
                _add_row(label, s, lat_str)

    # Reference upper bound: Native Devanagari Hybrid + Reranker
    rerank_p = results_dir / f"rerank_bge-reranker-v2-m3_{split_name}.json"
    if rerank_p.exists():
        data = json.loads(rerank_p.read_text(encoding="utf-8"))
        s = data["scripts"]["devanagari"]["metrics"]["summary"]
        _add_row("[Ref] Native Devanagari Hybrid+Rerank", s, "—")

    print("\n=== Romanized Nepali Query Normalization Ablation ===\n")
    print(tabulate(rows, headers=headers, tablefmt="github"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Romanized -> Devanagari query normalization & retrieval ablation."
    )
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/dev.jsonl"))
    parser.add_argument("--split-name", type=str, default="dev")
    parser.add_argument("--model", type=str, default=DEFAULT_GROQ_MODEL)
    parser.add_argument("--results-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-call Groq API even if cached normalized queries JSON already exists.",
    )
    parser.add_argument(
        "--strict-gold-only",
        action="store_true",
        help="Exclude acceptable_chunk_ids when scoring retrieval metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_items = load_eval_jsonl(args.eval_file)
    include_acceptable = not args.strict_gold_only

    model_slug = args.model.replace("/", "_")
    norm_out = args.results_dir / f"normalized_queries_{model_slug}_{args.split_name}.json"
    bm25_out = args.results_dir / f"bm25_norm_romanized_{args.split_name}.json"
    gpu_out = args.results_dir / f"norm_romanized_bge-m3_rerank_{args.split_name}.json"

    norm_payload = normalize_dev_queries(
        eval_items,
        model=args.model,
        out_path=norm_out,
        force_refresh=args.force_refresh,
    )
    print(
        f"Normalization stats: avg={norm_payload['diagnostics']['avg_norm_ms']:.1f} ms/q, "
        f"p95={norm_payload['diagnostics']['p95_norm_ms']:.1f} ms/q, "
        f"total_tokens={norm_payload['diagnostics']['total_tokens']}, "
        f"errors={norm_payload['num_errors']}"
    )

    bm25_norm = evaluate_bm25_on_normalized(
        eval_items,
        norm_payload,
        chunks_path=args.chunks,
        include_acceptable=include_acceptable,
        out_path=bm25_out,
    )

    gpu_norm = None
    if gpu_out.exists():
        gpu_norm = score_gpu_norm_results(
            eval_items,
            gpu_out,
            include_acceptable=include_acceptable,
        )
    else:
        print(
            f"\nNote: GPU retrieval file not found yet ({gpu_out}).\n"
            "Run notebooks/03_query_norm_retrieval.ipynb on Kaggle/Colab T4 GPU "
            "and re-run this script to complete the full Dense + Hybrid + Reranker table."
        )

    print_romanized_comparison_table(
        args.results_dir,
        args.split_name,
        bm25_norm,
        norm_payload,
        gpu_norm,
    )


if __name__ == "__main__":
    main()
