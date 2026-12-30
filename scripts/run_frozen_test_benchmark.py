#!/usr/bin/env python3
"""Frozen test.jsonl Retrieval Benchmark + Paired Bootstrap Significance Tests.

Loads all available frozen test.jsonl retrieval predictions in ``results/retrieval/``:
  - BM25 (Okapi)
  - Dense: intfloat/multilingual-e5-large
  - Dense: BAAI/bge-m3
  - Hybrid RRF (Naive)
  - Hybrid RRF (Script-Aware)
  - Script-Aware Hybrid + bge-reranker-v2-m3 (from notebooks/04_frozen_test_benchmark.ipynb)
  - Romanized Query Normalization (qwen3.8-27b) + BM25 / Dense / Hybrid / Hybrid+Rerank

Computes:
  1. Canonical retrieval metrics via ``src.evaluation.retrieval_metrics`` (scoring &
     enriching GPU prediction JSONs automatically if needed).
  2. 95% percentile bootstrap confidence intervals (B=10,000, seed=42) on
     Recall@1, Recall@5, Recall@10, MRR@10, and nDCG@10.
  3. Two-sided paired bootstrap significance tests (B=10,000, seed=42) for key
     ablation hypotheses.
  4. Saves publication-ready JSON summary to
     ``results/retrieval/test_significance_summary.json`` and prints Markdown tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tabulate import tabulate

from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.evaluation.significance import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_ci,
    extract_per_query_vector,
    paired_bootstrap_test,
)

SCRIPTS: tuple[str, ...] = ("devanagari", "romanized", "english")
CI_METRICS: tuple[str, ...] = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def load_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _ensure_canonical_metrics(
    eval_items: list[dict[str, Any]],
    results_dir: Path,
    split_name: str,
    *,
    include_acceptable: bool = True,
) -> None:
    """Compute and persist canonical metrics for GPU output files if missing or stale."""
    rerank_p = results_dir / f"rerank_bge-reranker-v2-m3_{split_name}.json"
    if rerank_p.exists():
        payload = json.loads(rerank_p.read_text(encoding="utf-8"))
        for script in SCRIPTS:
            preds = payload["scripts"][script]["predictions"]
            rankings = {qid: [p["chunk_id"] for p in items] for qid, items in preds.items()}
            payload["scripts"][script]["metrics"] = evaluate_retrieval(
                eval_items,
                rankings,
                ks=(1, 3, 5, 10, 20),
                mrr_k=10,
                ndcg_k=10,
                include_acceptable=include_acceptable,
            )
        rerank_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    norm_gpu_p = results_dir / f"norm_romanized_bge-m3_rerank_{split_name}.json"
    if norm_gpu_p.exists():
        payload = json.loads(norm_gpu_p.read_text(encoding="utf-8"))
        for stage_data in payload["stages"].values():
            preds = stage_data["predictions"]
            rankings = {qid: [p["chunk_id"] for p in items] for qid, items in preds.items()}
            stage_data["metrics"] = evaluate_retrieval(
                eval_items,
                rankings,
                ks=(1, 3, 5, 10, 20),
                mrr_k=10,
                ndcg_k=10,
                include_acceptable=include_acceptable,
            )
        norm_gpu_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fmt_pct_ci(ci_dict: dict[str, float]) -> str:
    return (
        f"{ci_dict['mean'] * 100:.2f}% "
        f"[{ci_dict['ci_low'] * 100:.1f}, {ci_dict['ci_high'] * 100:.1f}]"
    )


def _fmt_dec_ci(ci_dict: dict[str, float]) -> str:
    return f"{ci_dict['mean']:.4f} [{ci_dict['ci_low']:.3f}, {ci_dict['ci_high']:.3f}]"


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen test.jsonl retrieval benchmark with 95% CIs and paired bootstrap tests."
    )
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/test.jsonl"))
    parser.add_argument("--split-name", type=str, default="test")
    parser.add_argument("--results-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--strict-gold-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_items = load_eval_jsonl(args.eval_file)
    include_acceptable = not args.strict_gold_only

    _ensure_canonical_metrics(
        eval_items,
        args.results_dir,
        args.split_name,
        include_acceptable=include_acceptable,
    )

    # Load all available systems keyed by (script, system_key) -> (label, per_query_dict)
    systems_by_script: dict[str, list[tuple[str, str, dict[str, Any]]]] = {s: [] for s in SCRIPTS}

    standard_files = [
        ("bm25", "BM25 (Okapi)", f"bm25_{args.split_name}.json"),
        ("me5", "Dense: mE5-large", f"dense_multilingual-e5-large_{args.split_name}.json"),
        ("bge_m3", "Dense: BGE-M3", f"dense_bge-m3_{args.split_name}.json"),
        ("hybrid_naive", "Hybrid RRF (Naive)", f"hybrid_rrf_bge-m3_{args.split_name}.json"),
        ("hybrid_aware", "Hybrid RRF (Script-Aware)", f"hybrid_rrf_script_aware_bge-m3_{args.split_name}.json"),
        ("hybrid_rerank", "Hybrid + bge-reranker-v2-m3", f"rerank_bge-reranker-v2-m3_{args.split_name}.json"),
    ]
    for sys_key, label, fname in standard_files:
        p = args.results_dir / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for script in SCRIPTS:
            systems_by_script[script].append(
                (sys_key, label, data["scripts"][script]["metrics"]["per_query"])
            )

    # Romanized query normalization systems
    bm25_norm_p = args.results_dir / f"bm25_norm_romanized_{args.split_name}.json"
    if bm25_norm_p.exists():
        data = json.loads(bm25_norm_p.read_text(encoding="utf-8"))
        systems_by_script["romanized"].append(
            ("norm_bm25", "Norm (qwen3.8-27b) + BM25", data["metrics"]["per_query"])
        )

    norm_gpu_p = args.results_dir / f"norm_romanized_bge-m3_rerank_{args.split_name}.json"
    if norm_gpu_p.exists():
        data = json.loads(norm_gpu_p.read_text(encoding="utf-8"))
        for st_key, sys_key, label in [
            ("dense_bge_m3", "norm_dense", "Norm + Dense BGE-M3"),
            ("hybrid_rrf", "norm_hybrid", "Norm + Hybrid RRF"),
            ("hybrid_rrf_rerank", "norm_hybrid_rerank", "Norm + Hybrid + bge-reranker-v2-m3"),
        ]:
            if st_key in data["stages"]:
                systems_by_script["romanized"].append(
                    (sys_key, label, data["stages"][st_key]["metrics"]["per_query"])
                )

    # 1. Compute 95% CIs for every system x script
    ci_summary: dict[str, dict[str, Any]] = {s: {} for s in SCRIPTS}
    main_rows: list[list[str]] = []

    for script in SCRIPTS:
        for sys_key, label, per_q in systems_by_script[script]:
            metrics_ci: dict[str, dict[str, float]] = {}
            for m in CI_METRICS:
                _, vec = extract_per_query_vector(per_q, m)
                ci = bootstrap_ci(vec, n_resamples=args.n_resamples, seed=args.seed)
                metrics_ci[m] = {
                    "mean": round(ci.mean, 6),
                    "ci_low": round(ci.ci_low, 6),
                    "ci_high": round(ci.ci_high, 6),
                    "n_queries": ci.n_queries,
                }
            ci_summary[script][sys_key] = {"label": label, "metrics": metrics_ci}
            main_rows.append(
                [
                    script.capitalize(),
                    label,
                    _fmt_pct_ci(metrics_ci["recall@5"]),
                    _fmt_dec_ci(metrics_ci["mrr@10"]),
                    _fmt_dec_ci(metrics_ci["ndcg@10"]),
                ]
            )

    # 2. Paired bootstrap significance tests on key comparisons
    lookup: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {
        (script, sys_key): (label, per_q)
        for script in SCRIPTS
        for sys_key, label, per_q in systems_by_script[script]
    }

    comparisons: list[tuple[str, tuple[str, str], tuple[str, str]]] = []
    for script in SCRIPTS:
        comparisons.extend(
            [
                (script.capitalize(), (script, "bm25"), (script, "bge_m3")),
                (script.capitalize(), (script, "me5"), (script, "bge_m3")),
                (script.capitalize(), (script, "hybrid_naive"), (script, "hybrid_aware")),
                (script.capitalize(), (script, "bge_m3"), (script, "hybrid_aware")),
                (script.capitalize(), (script, "hybrid_aware"), (script, "hybrid_rerank")),
            ]
        )
    comparisons.extend(
        [
            ("Romanized", ("romanized", "bm25"), ("romanized", "norm_bm25")),
            ("Romanized", ("romanized", "hybrid_rerank"), ("romanized", "norm_bm25")),
            ("Romanized", ("romanized", "hybrid_rerank"), ("romanized", "norm_hybrid_rerank")),
            ("Romanized", ("romanized", "norm_bm25"), ("romanized", "norm_hybrid_rerank")),
            (
                "Cross-Script Gap",
                ("devanagari", "hybrid_rerank"),
                ("romanized", "norm_hybrid_rerank"),
            ),
        ]
    )

    sig_records: list[dict[str, Any]] = []
    sig_rows: list[list[str]] = []

    for scope, key_a, key_b in comparisons:
        if key_a not in lookup or key_b not in lookup:
            continue
        label_a, pq_a = lookup[key_a]
        label_b, pq_b = lookup[key_b]
        qids = sorted(pq_a.keys())

        per_metric: dict[str, dict[str, Any]] = {}
        for m in ("recall@5", "mrr@10", "ndcg@10"):
            _, va = extract_per_query_vector(pq_a, m, qids=qids)
            _, vb = extract_per_query_vector(pq_b, m, qids=qids)
            res = paired_bootstrap_test(
                va,
                vb,
                metric=m,
                system_a=label_a,
                system_b=label_b,
                n_resamples=args.n_resamples,
                seed=args.seed,
            )
            per_metric[m] = {
                "mean_a": round(res.mean_a, 6),
                "mean_b": round(res.mean_b, 6),
                "delta": round(res.delta, 6),
                "ci_low": round(res.ci_low, 6),
                "ci_high": round(res.ci_high, 6),
                "p_value": round(res.p_value, 6),
                "significance": res.significance,
            }

        sig_records.append(
            {
                "scope": scope,
                "system_a": f"{key_a[0]}:{key_a[1]}",
                "system_b": f"{key_b[0]}:{key_b[1]}",
                "label_a": label_a,
                "label_b": label_b,
                "metrics": per_metric,
            }
        )
        nd = per_metric["ndcg@10"]
        r5 = per_metric["recall@5"]
        sig_rows.append(
            [
                scope,
                f"{label_b} vs. {label_a}",
                f"{r5['delta'] * 100:+.2f} pp ({r5['significance']})",
                f"{nd['delta']:+.4f} [{nd['ci_low']:+.3f}, {nd['ci_high']:+.3f}]",
                f"{_fmt_p(nd['p_value'])} ({nd['significance']})",
            ]
        )

    out_path = args.results_dir / f"{args.split_name}_significance_summary.json"
    summary_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_file": str(args.eval_file),
        "split_name": args.split_name,
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "include_acceptable": include_acceptable,
        "systems": ci_summary,
        "paired_tests": sig_records,
    }
    out_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== Frozen Retrieval Benchmark ({args.eval_file}, B={args.n_resamples}, 95% CI) ===\n"
    )
    print(
        tabulate(
            main_rows,
            headers=["Script", "Retriever", "Recall@5 [95% CI]", "MRR@10 [95% CI]", "nDCG@10 [95% CI]"],
            tablefmt="github",
        )
    )
    print("\n=== Paired Bootstrap Significance Tests (Two-Sided, B=10,000) ===\n")
    print(
        tabulate(
            sig_rows,
            headers=["Scope", "Comparison (B vs. A)", "Δ Recall@5", "Δ nDCG@10 [95% CI]", "p-value (nDCG@10)"],
            tablefmt="github",
        )
    )
    print(f"\nSaved significance summary to: {out_path}")


if __name__ == "__main__":
    main()
