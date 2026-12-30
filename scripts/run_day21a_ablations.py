#!/usr/bin/env python3
"""Research ablations: orthographic robustness and parallel-corpus leakage.

Produces two publication-ready JSON artifacts with 10,000-resample paired
bootstrap 95% CIs and two-sided p-values:
  1. ``results/retrieval/orthographic_robustness_test.json``
  2. ``results/retrieval/leakage_ablation_test.json``

Workflow:
  - Runs local BM25 immediately (no GPU required).
  - Automatically incorporates Kaggle/Colab GPU outputs when present in
    ``results/retrieval/``:
      * ``day21a_en_chunk_embeddings.npz`` (58 EN chunk embeddings for BGE-M3 & mE5)
      * ``day21a_variant_gpu_results.json`` (82 variant rankings for raw BGE-M3,
        Norm+BGE-M3, Norm+Hybrid, Norm+Hybrid+Reranker)
  - Uses exact precomputed base rankings from the frozen ``test.jsonl`` benchmark
    so base vs. variant and ``ne_only`` vs. ``all_langs`` comparisons are 100%
    apples-to-apples with zero re-encoding drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from tabulate import tabulate

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.ablation_metrics import (
    compare_orthographic_systems,
    evaluate_leakage_ablation,
    evaluate_orthographic_robustness,
)
from src.evaluation.significance import DEFAULT_N_RESAMPLES, DEFAULT_SEED
from src.retrieval.bm25 import BM25Retriever, load_corpus
from src.retrieval.dense import l2_normalize


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _extract_id_list(preds: list[dict[str, Any]]) -> list[str]:
    return [str(p["chunk_id"]) for p in preds]


def _run_bm25_rankings(
    retriever: BM25Retriever,
    queries_by_key: dict[str, str],
    top_k: int = 25,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key, qtext in queries_by_key.items():
        hits = retriever.retrieve(qtext, top_k=top_k)
        out[key] = [h.chunk_id for h in hits]
    return out


def _run_faiss_en_leakage(
    *,
    model_slug: str,
    en_emb_key: str,
    en_npz: Any,
    embeddings_root: Path,
    eval_items: list[dict[str, Any]],
    top_k: int = 25,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Run exact FAISS IndexFlatIP search on ne_only (1,336) vs all_langs (1,394)."""
    model_dir = embeddings_root / model_slug
    ne_ids: list[str] = json.loads((model_dir / "chunk_ids.json").read_text(encoding="utf-8"))
    ne_embs = l2_normalize(np.load(model_dir / "chunk_embeddings.npy"))

    en_ids = [str(x) for x in en_npz["en_chunk_ids"].tolist()]
    en_embs = l2_normalize(en_npz[en_emb_key])

    if ne_embs.shape[0] != len(ne_ids) or en_embs.shape[0] != len(en_ids):
        raise ValueError(
            f"Embedding/ID mismatch for {model_slug}: "
            f"ne=({ne_embs.shape[0]}, {len(ne_ids)}), en=({en_embs.shape[0]}, {len(en_ids)})"
        )

    all_ids = ne_ids + en_ids
    all_embs = np.ascontiguousarray(np.vstack([ne_embs, en_embs]), dtype=np.float32)

    q_npz = np.load(model_dir / "test_query_embeddings.npz", allow_pickle=True)
    qids_all = [str(x) for x in q_npz["qids"].tolist()]
    en_q_embs = l2_normalize(q_npz["english"])
    qid_to_row = {qid: i for i, qid in enumerate(qids_all)}

    answerable_qids = [
        it["qid"]
        for it in eval_items
        if it.get("question_type") != "unanswerable" and it.get("evidence_mode") != "none"
    ]
    rows = [qid_to_row[qid] for qid in answerable_qids]
    q_mat = np.ascontiguousarray(en_q_embs[rows], dtype=np.float32)

    idx_ne = faiss.IndexFlatIP(ne_embs.shape[1])
    idx_ne.add(ne_embs)
    _, ne_hits = idx_ne.search(q_mat, top_k)

    idx_all = faiss.IndexFlatIP(all_embs.shape[1])
    idx_all.add(all_embs)
    _, all_hits = idx_all.search(q_mat, top_k)

    rankings_ne: dict[str, list[str]] = {}
    rankings_all: dict[str, list[str]] = {}
    for i, qid in enumerate(answerable_qids):
        rankings_ne[qid] = [ne_ids[j] for j in ne_hits[i].tolist()]
        rankings_all[qid] = [all_ids[j] for j in all_hits[i].tolist()]
    return rankings_ne, rankings_all


def run_leakage_ablation_suite(
    *,
    chunks_path: Path,
    eval_items: list[dict[str, Any]],
    embeddings_root: Path,
    en_emb_path: Path,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute Parallel-Corpus Leakage Ablation for BM25 (+ BGE-M3 & mE5 if GPU file exists)."""
    ne_chunks = load_corpus(chunks_path, languages=("ne",))
    all_chunks = load_corpus(chunks_path, languages=None)
    chunk_meta = {
        c["chunk_id"]: {"doc_id": c["doc_id"], "language": c["language"]}
        for c in all_chunks
    }

    answerable = [
        it
        for it in eval_items
        if it.get("question_type") != "unanswerable" and it.get("evidence_mode") != "none"
    ]
    en_queries = {it["qid"]: it["query_english"] for it in answerable}

    # 1. BM25 (always available locally)
    bm25_ne = BM25Retriever(ne_chunks)
    bm25_all = BM25Retriever(all_chunks)
    bm25_rank_ne = _run_bm25_rankings(bm25_ne, en_queries, top_k=25)
    bm25_rank_all = _run_bm25_rankings(bm25_all, en_queries, top_k=25)

    systems: dict[str, Any] = {
        "bm25": evaluate_leakage_ablation(
            eval_items,
            bm25_rank_ne,
            bm25_rank_all,
            chunk_meta,
            n_resamples=n_resamples,
            seed=seed,
        )
    }

    gpu_loaded = False
    if en_emb_path.exists():
        en_npz = np.load(en_emb_path, allow_pickle=True)
        for slug, key in [
            ("bge-m3", "bge_m3_en_embeddings"),
            ("multilingual-e5-large", "me5_en_embeddings"),
        ]:
            r_ne, r_all = _run_faiss_en_leakage(
                model_slug=slug,
                en_emb_key=key,
                en_npz=en_npz,
                embeddings_root=embeddings_root,
                eval_items=eval_items,
                top_k=25,
            )
            systems[slug] = evaluate_leakage_ablation(
                eval_items,
                r_ne,
                r_all,
                chunk_meta,
                n_resamples=n_resamples,
                seed=seed,
            )
        gpu_loaded = True

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "day21a_parallel_corpus_leakage_ablation",
        "eval_file": "data/eval/test.jsonl",
        "corpus_sizes": {
            "ne_only": len(ne_chunks),
            "all_langs": len(all_chunks),
            "added_en_chunks": len(all_chunks) - len(ne_chunks),
            "added_en_doc_ids": sorted(
                {c["doc_id"] for c in all_chunks if c.get("language") == "en"}
            ),
        },
        "gpu_dense_included": gpu_loaded,
        "bootstrap_config": {
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence": 0.95,
            "include_acceptable": True,
        },
        "systems": systems,
    }


def run_orthographic_robustness_suite(
    *,
    chunks_path: Path,
    eval_items: list[dict[str, Any]],
    results_dir: Path,
    norm_variants_path: Path,
    gpu_variants_path: Path,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute Orthographic Robustness Ablation across the 41 answerable variant items."""
    ne_chunks = load_corpus(chunks_path, languages=("ne",))
    bm25_ne = BM25Retriever(ne_chunks)

    variant_items = [
        it
        for it in eval_items
        if it.get("question_type") != "unanswerable"
        and it.get("evidence_mode") != "none"
        and it.get("query_romanized_variants")
    ]

    norm_base_path = results_dir / "normalized_queries_qwen_qwen3.8-27b_test.json"
    norm_base_data = json.loads(norm_base_path.read_text(encoding="utf-8"))["queries"]
    norm_var_data = (
        json.loads(norm_variants_path.read_text(encoding="utf-8"))["variants"]
        if norm_variants_path.exists()
        else {}
    )

    # Local BM25 systems (raw_bm25 & norm_bm25)
    raw_bm25_by_qid: dict[str, list[list[str]]] = {}
    norm_bm25_by_qid: dict[str, list[list[str]]] = {}
    for it in variant_items:
        qid = it["qid"]
        raw_spellings = [it["query_romanized"]] + list(it["query_romanized_variants"])
        raw_bm25_by_qid[qid] = [
            [h.chunk_id for h in bm25_ne.retrieve(q, top_k=25)] for q in raw_spellings
        ]
        if norm_var_data and qid in norm_base_data:
            base_norm = norm_base_data[qid].get("normalized_devanagari") or norm_base_data[qid]["normalized_query"]
            var_norms = [
                norm_var_data[f"{qid}__v{idx}"]["normalized_query"]
                for idx in range(1, len(it["query_romanized_variants"]) + 1)
            ]
            norm_bm25_by_qid[qid] = [
                [h.chunk_id for h in bm25_ne.retrieve(q, top_k=25)]
                for q in ([base_norm] + var_norms)
            ]

    systems_rankings: dict[str, dict[str, list[list[str]]]] = {
        "raw_bm25": raw_bm25_by_qid,
    }
    if len(norm_bm25_by_qid) == len(variant_items):
        systems_rankings["norm_bm25"] = norm_bm25_by_qid

    gpu_loaded = False
    if gpu_variants_path.exists():
        gpu_data = json.loads(gpu_variants_path.read_text(encoding="utf-8"))["systems"]
        base_raw_bge = json.loads(
            (results_dir / "dense_bge-m3_test.json").read_text(encoding="utf-8")
        )["scripts"]["romanized"]["predictions"]
        base_norm_stages = json.loads(
            (results_dir / "norm_romanized_bge-m3_rerank_test.json").read_text(encoding="utf-8")
        )["stages"]

        mapping = [
            ("raw_bge_m3", base_raw_bge, gpu_data["raw_bge_m3"]),
            ("norm_bge_m3", base_norm_stages["dense_bge_m3"]["predictions"], gpu_data["norm_bge_m3"]),
            ("norm_hybrid_rrf", base_norm_stages["hybrid_rrf"]["predictions"], gpu_data["norm_hybrid_rrf"]),
            (
                "norm_hybrid_rrf_rerank",
                base_norm_stages["hybrid_rrf_rerank"]["predictions"],
                gpu_data["norm_hybrid_rrf_rerank"],
            ),
        ]
        for sys_name, base_preds, var_preds in mapping:
            by_qid: dict[str, list[list[str]]] = {}
            for it in variant_items:
                qid = it["qid"]
                n_v = len(it["query_romanized_variants"])
                spell_lists = [_extract_id_list(base_preds[qid])]
                for idx in range(1, n_v + 1):
                    spell_lists.append(_extract_id_list(var_preds[f"{qid}__v{idx}"]))
                by_qid[qid] = spell_lists
            systems_rankings[sys_name] = by_qid
        gpu_loaded = True

    evaluated_systems = {
        name: evaluate_orthographic_robustness(
            eval_items,
            rankings,
            include_acceptable=True,
            n_resamples=n_resamples,
            seed=seed,
        )
        for name, rankings in systems_rankings.items()
    }

    comparisons: dict[str, Any] = {}
    comparison_pairs = [
        ("raw_bm25", "norm_bm25"),
        ("raw_bge_m3", "norm_bge_m3"),
        ("raw_bge_m3", "norm_hybrid_rrf"),
        ("raw_bge_m3", "norm_hybrid_rrf_rerank"),
        ("norm_bge_m3", "norm_hybrid_rrf_rerank"),
    ]
    for sys_a, sys_b in comparison_pairs:
        if sys_a in evaluated_systems and sys_b in evaluated_systems:
            comparisons[f"{sys_b}__vs__{sys_a}"] = compare_orthographic_systems(
                evaluated_systems[sys_a],
                evaluated_systems[sys_b],
                system_a=sys_a,
                system_b=sys_b,
                n_resamples=n_resamples,
                seed=seed,
            )

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "day21a_orthographic_robustness_ablation",
        "eval_file": "data/eval/test.jsonl",
        "n_answerable_items_with_variants": len(variant_items),
        "n_spellings_per_item": 3,
        "gpu_systems_included": gpu_loaded,
        "bootstrap_config": {
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence": 0.95,
            "include_acceptable": True,
        },
        "systems": evaluated_systems,
        "paired_comparisons": comparisons,
    }


def _print_leakage_summary(payload: dict[str, Any]) -> None:
    print("\n=== PARALLEL-CORPUS LEAKAGE ABLATION ===")
    rows = []
    for sys_name, sys_data in payload["systems"].items():
        for subset_name in ("all_answerable", "parallel_mp_queries", "non_mp_queries"):
            sub = sys_data["subsets"][subset_name]
            s_ne = sub["strict_nepali_gold"]["ne_only"]["ndcg@10"]["mean"]
            s_all = sub["strict_nepali_gold"]["all_langs"]["ndcg@10"]["mean"]
            s_p = sub["strict_nepali_gold"]["paired_test_all_vs_ne"]["ndcg@10"]["significance"]
            hj1 = sub["english_chunk_hijack_under_all_langs"]["en_in_top1_rate"]["mean"]
            hj5 = sub["english_chunk_hijack_under_all_langs"]["en_in_top5_rate"]["mean"]
            doc_ne = sub["parallel_equivalent_doc_level"]["ne_only"]["doc_hit@5"]["mean"]
            doc_all = sub["parallel_equivalent_doc_level"]["all_langs_parallel_equiv"]["doc_hit@5"]["mean"]
            doc_p = sub["parallel_equivalent_doc_level"]["paired_test_all_vs_ne"]["doc_hit@5"]["significance"]
            rows.append([
                sys_name,
                f"{subset_name} (n={sub['n_queries']})",
                f"{s_ne:.3f} -> {s_all:.3f} ({s_p})",
                f"{hj1*100:.1f}%",
                f"{hj5*100:.1f}%",
                f"{doc_ne*100:.1f}% -> {doc_all*100:.1f}% ({doc_p})",
            ])
    print(
        tabulate(
            rows,
            headers=[
                "Retriever",
                "Subset",
                "Nepali-Gold nDCG@10",
                "EN Hijack@1",
                "EN Hijack@5",
                "Doc Hit@5 (Parallel-Equiv)",
            ],
            tablefmt="github",
        )
    )


def _print_orthographic_summary(payload: dict[str, Any]) -> None:
    print("\n=== ORTHOGRAPHIC ROBUSTNESS ABLATION (41 ITEMS x 3 SPELLINGS) ===")
    rows = []
    for sys_name, sys_data in payload["systems"].items():
        s = sys_data["summary"]
        rows.append([
            sys_name,
            f"{s['ndcg_mean']['mean']:.3f} [{s['ndcg_mean']['ci_low']:.3f}, {s['ndcg_mean']['ci_high']:.3f}]",
            f"{s['ndcg_min']['mean']:.3f}",
            f"{s['ndcg_std']['mean']:.4f}",
            f"{s['ndcg_range']['mean']:.4f}",
            f"{s['top1_flip']['mean']*100:.1f}%",
            f"{s['top5_jaccard_mean']['mean']:.3f}",
        ])
    print(
        tabulate(
            rows,
            headers=[
                "System",
                "Mean nDCG@10 (95% CI)",
                "Worst-Case nDCG@10",
                "Within-Q Std",
                "Within-Q Range",
                "Top-1 Flip Rate",
                "Top-5 Jaccard",
            ],
            tablefmt="github",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run orthographic robustness and leakage ablations.")
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/test.jsonl"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("data/processed/embeddings"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument(
        "--norm-variants",
        type=Path,
        default=Path("results/retrieval/normalized_romanized_variants_qwen_qwen3.8-27b_test.json"),
    )
    parser.add_argument(
        "--en-chunk-embeddings",
        type=Path,
        default=Path("results/retrieval/day21a_en_chunk_embeddings.npz"),
    )
    parser.add_argument(
        "--gpu-variants",
        type=Path,
        default=Path("results/retrieval/day21a_variant_gpu_results.json"),
    )
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    eval_items = load_jsonl(args.eval_file)

    leakage_payload = run_leakage_ablation_suite(
        chunks_path=args.chunks,
        eval_items=eval_items,
        embeddings_root=args.embeddings_root,
        en_emb_path=args.en_chunk_embeddings,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    leakage_out = args.results_dir / "leakage_ablation_test.json"
    leakage_out.write_text(json.dumps(leakage_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_leakage_summary(leakage_payload)
    print(f"Saved: {leakage_out} (gpu_dense_included={leakage_payload['gpu_dense_included']})")

    ortho_payload = run_orthographic_robustness_suite(
        chunks_path=args.chunks,
        eval_items=eval_items,
        results_dir=args.results_dir,
        norm_variants_path=args.norm_variants,
        gpu_variants_path=args.gpu_variants,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    ortho_out = args.results_dir / "orthographic_robustness_test.json"
    ortho_out.write_text(json.dumps(ortho_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_orthographic_summary(ortho_payload)
    print(f"Saved: {ortho_out} (gpu_systems_included={ortho_payload['gpu_systems_included']})")

    if not leakage_payload["gpu_dense_included"] or not ortho_payload["gpu_systems_included"]:
        print(
            "\nNOTE: GPU artifacts not yet found in results/retrieval/. "
            "Run notebooks/05_day21a_ablations.ipynb on Kaggle/Colab T4 GPU, "
            "extract day21a_en_chunk_embeddings.npz and day21a_variant_gpu_results.json "
            "into results/retrieval/, and re-run this script for full dense + reranker results."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
