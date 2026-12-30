#!/usr/bin/env python3
"""Reviewer-Gap Retrieval Ablations on Frozen test.jsonl (100% Local Evaluation).

Closes two primary IR reviewer questions with 10,000-resample bootstrap 95% CIs
and two-sided paired bootstrap p-values (seed=42):

  1. Non-LLM Deterministic Romanized -> Devanagari Transliteration Baseline:
     Isolates deterministic local script conversion (<0.1 ms/q) and static 11-term prompt
     glossary lookup from 27B LLM contextual normalization across:
       - Raw Romanized BM25
       - Pure Phonetic Transliteration + BM25 (local, <0.1 ms/q)
       - Phonetic + Exact 11-Term Prompt Glossary + BM25 (local, <0.1 ms/q)
       - LLM Norm (qwen/qwen3.8-27b) + BM25
       - Raw Romanized Dense BGE-M3
       - Zero-LLM Dual-Query Hybrid RRF (Phonetic BM25 + Raw Romanized BGE-M3)
       - Zero-LLM Dual-Query Hybrid RRF (Phonetic+Glossary BM25 + Raw Romanized BGE-M3)
       - LLM Norm + Hybrid RRF & LLM Norm + Hybrid + bge-reranker-v2-m3
     Also stratifies Pure Phonetic vs. LLM Norm by ``code_mixed_romanized``
     (non-code-mixed n=39 vs. code-mixed n=167) to prove empirically why open
     English code-mixing requires translation beyond phonetic script mapping.

  2. Symmetric English -> Nepali Devanagari Query Translation Ablation:
     Evaluates ``translated_english_queries_qwen_qwen3.8-27b_test.json`` (when
     present) on BM25 and Dual-Query Cross-Lingual Hybrid RRF (Translated-EN
     Devanagari BM25 + Raw-EN BGE-M3 Dense), comparing against Raw English BM25,
     Raw English BGE-M3, Raw English Naive Hybrid RRF (-38.8 pp collapse), and
     Raw English Script-Aware Hybrid + bge-reranker-v2-m3.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from tabulate import tabulate

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.evaluation.significance import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_ci,
    extract_per_query_vector,
    paired_bootstrap_test,
)
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever, l2_normalize
from src.retrieval.hybrid import reciprocal_rank_fusion
from src.retrieval.roman_transliterator import DeterministicRomanTransliterator

METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")
METRICS_WITH_R25 = ("recall@1", "recall@5", "recall@10", "recall@25", "mrr@10", "ndcg@10")

# Standard English function-word / stopword set for testing whether stopword removal fixes Naive RRF
ENGLISH_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in",
        "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were", "will",
        "with", "under", "what", "which", "who", "whom", "when", "where", "why", "how",
        "can", "may", "must", "shall", "should", "would", "could", "do", "does", "did",
        "have", "had", "been", "being", "this", "these", "those", "their", "there", "than",
        "then", "into", "over", "after", "before", "between", "within", "without", "not",
        "no", "nor", "if", "any", "all", "each", "per", "such", "only", "other", "more",
        "most", "some",
    }
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(pct * len(sorted_vals)), len(sorted_vals) - 1)
    return sorted_vals[idx]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _ci_block(
    per_query: Any,
    *,
    qids: list[str] | None = None,
    metrics: tuple[str, ...] = METRICS,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for m in metrics:
        _, vec = extract_per_query_vector(per_query, m, qids=qids)
        ci = bootstrap_ci(vec, n_resamples=n_resamples, seed=seed)
        out[m] = {
            "mean": round(ci.mean, 6),
            "ci_low": round(ci.ci_low, 6),
            "ci_high": round(ci.ci_high, 6),
            "n_queries": ci.n_queries,
        }
    return out


def _paired_block(
    pq_a: Any,
    pq_b: Any,
    *,
    label_a: str,
    label_b: str,
    qids: list[str],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    per_m: dict[str, Any] = {}
    for m in ("recall@5", "mrr@10", "ndcg@10"):
        _, va = extract_per_query_vector(pq_a, m, qids=qids)
        _, vb = extract_per_query_vector(pq_b, m, qids=qids)
        res = paired_bootstrap_test(
            va,
            vb,
            metric=m,
            system_a=label_a,
            system_b=label_b,
            n_resamples=n_resamples,
            seed=seed,
        )
        per_m[m] = {
            "mean_a": round(res.mean_a, 6),
            "mean_b": round(res.mean_b, 6),
            "delta": round(res.delta, 6),
            "ci_low": round(res.ci_low, 6),
            "ci_high": round(res.ci_high, 6),
            "p_value": round(res.p_value, 6),
            "significance": res.significance,
        }
    return {"label_a": label_a, "label_b": label_b, "n_queries": len(qids), "metrics": per_m}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local reviewer-gap retrieval ablations.")
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/test.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument(
        "--bge-dir",
        type=Path,
        default=Path("data/processed/embeddings/bge-m3"),
    )
    parser.add_argument(
        "--translated-en",
        type=Path,
        default=Path("results/retrieval/translated_english_queries_qwen_qwen3.8-27b_test.json"),
    )
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    eval_items = load_jsonl(args.eval_file)
    ans_items = [
        it
        for it in eval_items
        if it.get("question_type") != "unanswerable" and it.get("evidence_mode") != "none"
    ]
    ans_qids = [it["qid"] for it in ans_items]
    codemix_qids = [it["qid"] for it in ans_items if it.get("code_mixed_romanized")]
    pure_rom_qids = [it["qid"] for it in ans_items if not it.get("code_mixed_romanized")]

    bm25 = BM25Retriever.from_jsonl(args.chunks, languages=("ne",))
    dense_bge = DenseRetriever.from_artifacts(
        args.bge_dir,
        args.chunks,
        languages=("ne",),
    )
    q_npz = np.load(args.bge_dir / "test_query_embeddings.npz", allow_pickle=True)
    npz_qids = [str(x) for x in q_npz["qids"].tolist()]
    qid_to_idx = {q: i for i, q in enumerate(npz_qids)}
    rom_vecs = l2_normalize(q_npz["romanized"])
    en_vecs = l2_normalize(q_npz["english"])

    # Load existing frozen test baselines
    bm25_test = json.loads((args.results_dir / "bm25_test.json").read_text(encoding="utf-8"))
    bge_test = json.loads((args.results_dir / "dense_bge-m3_test.json").read_text(encoding="utf-8"))
    naive_rrf_test = json.loads(
        (args.results_dir / "hybrid_rrf_bge-m3_test.json").read_text(encoding="utf-8")
    )
    rerank_test = json.loads(
        (args.results_dir / "rerank_bge-reranker-v2-m3_test.json").read_text(encoding="utf-8")
    )
    bm25_llm_norm = json.loads(
        (args.results_dir / "bm25_norm_romanized_test.json").read_text(encoding="utf-8")
    )
    gpu_llm_norm = json.loads(
        (args.results_dir / "norm_romanized_bge-m3_rerank_test.json").read_text(encoding="utf-8")
    )
    norm_queries_raw = json.loads(
        (args.results_dir / "normalized_queries_qwen_qwen3.8-27b_test.json").read_text(encoding="utf-8")
    )
    norm_variants_raw = json.loads(
        (args.results_dir / "normalized_romanized_variants_qwen_qwen3.8-27b_test.json").read_text(
            encoding="utf-8"
        )
    )

    # Separate unthrottled single-attempt API latencies (< 2,000 ms; max unthrottled = 1,077.9 ms)
    # from batch calls that incurred Groq free-tier HTTP 429 Retry-After sleeps (>= 3,632.6 ms).
    all_norm_lats = sorted(
        float(r["latency_ms"]) for r in norm_queries_raw["queries"].values() if not r.get("error")
    )
    unthrottled_norm_lats = [x for x in all_norm_lats if x < 2000.0]
    variant_norm_lats = sorted(
        float(r["latency_ms"]) for r in norm_variants_raw["variants"].values() if not r.get("error")
    )
    unthrottled_norm_p50_ms = round(_percentile(unthrottled_norm_lats, 0.50), 2)
    norm_latency_diagnostics = {
        "unthrottled_n": len(unthrottled_norm_lats),
        "unthrottled_mean_ms": round(float(np.mean(unthrottled_norm_lats)), 2),
        "unthrottled_p50_ms": unthrottled_norm_p50_ms,
        "unthrottled_p95_ms": round(_percentile(unthrottled_norm_lats, 0.95), 2),
        "variants_unthrottled_n": len(variant_norm_lats),
        "variants_unthrottled_p50_ms": round(_percentile(variant_norm_lats, 0.50), 2),
        "batch_with_429_backoff_n": len(all_norm_lats),
        "batch_with_429_backoff_mean_ms": round(float(np.mean(all_norm_lats)), 2),
        "batch_with_429_backoff_p50_ms": round(_percentile(all_norm_lats, 0.50), 2),
        "batch_with_429_backoff_p95_ms": round(_percentile(all_norm_lats, 0.95), 2),
    }

    # PART 1: Non-LLM Romanized -> Devanagari Transliteration Ablation
    trans_pure = DeterministicRomanTransliterator(use_glossary=False)
    trans_gloss = DeterministicRomanTransliterator(use_glossary=True)

    pure_bm25_ranks: dict[str, list[str]] = {}
    gloss_bm25_ranks: dict[str, list[str]] = {}
    dual_pure_rrf_ranks: dict[str, list[str]] = {}
    dual_gloss_rrf_ranks: dict[str, list[str]] = {}

    pure_lats_ms: list[float] = []
    gloss_lats_ms: list[float] = []
    sample_transliterations: list[dict[str, Any]] = []

    for idx, it in enumerate(ans_items):
        qid = it["qid"]
        rom_q = it["query_romanized"]

        r_pure = trans_pure.transliterate(rom_q)
        r_gloss = trans_gloss.transliterate(rom_q)
        pure_lats_ms.append(r_pure.latency_ms)
        gloss_lats_ms.append(r_gloss.latency_ms)

        if idx < 10:
            sample_transliterations.append(
                {
                    "qid": qid,
                    "code_mixed": bool(it.get("code_mixed_romanized")),
                    "query_romanized": rom_q,
                    "phonetic_pure": r_pure.transliterated_query,
                    "phonetic_plus_glossary": r_gloss.transliterated_query,
                    "gold_devanagari": it["query_devanagari"],
                }
            )

        b_pure = bm25.retrieve(r_pure.transliterated_query, top_k=100)
        b_gloss = bm25.retrieve(r_gloss.transliterated_query, top_k=100)
        d_rom = dense_bge.retrieve_by_vector(rom_vecs[qid_to_idx[qid]], top_k=100)

        pure_bm25_ranks[qid] = [h.chunk_id for h in b_pure[:25]]
        gloss_bm25_ranks[qid] = [h.chunk_id for h in b_gloss[:25]]

        rrf_pure = reciprocal_rank_fusion(
            b_pure, d_rom, rrf_k=60, drop_zero_score_lexical=True, top_k=25
        )
        rrf_gloss = reciprocal_rank_fusion(
            b_gloss, d_rom, rrf_k=60, drop_zero_score_lexical=True, top_k=25
        )
        dual_pure_rrf_ranks[qid] = [h.chunk_id for h in rrf_pure]
        dual_gloss_rrf_ranks[qid] = [h.chunk_id for h in rrf_gloss]

    m_pure_bm25 = evaluate_retrieval(eval_items, pure_bm25_ranks, ks=(1, 5, 10), mrr_k=10, ndcg_k=10)
    m_gloss_bm25 = evaluate_retrieval(eval_items, gloss_bm25_ranks, ks=(1, 5, 10), mrr_k=10, ndcg_k=10)
    m_dual_pure = evaluate_retrieval(eval_items, dual_pure_rrf_ranks, ks=(1, 5, 10), mrr_k=10, ndcg_k=10)
    m_dual_gloss = evaluate_retrieval(eval_items, dual_gloss_rrf_ranks, ks=(1, 5, 10), mrr_k=10, ndcg_k=10)

    rom_systems_pq: list[tuple[str, str, Any, float | None]] = [
        ("raw_rom_bm25", "Raw Romanized BM25", bm25_test["scripts"]["romanized"]["metrics"]["per_query"], 0.0),
        ("phonetic_pure_bm25", "Phonetic Translit (Pure, <0.1ms) + BM25", m_pure_bm25["per_query"], round(float(np.mean(pure_lats_ms)), 4)),
        ("phonetic_glossary_bm25", "Phonetic + 11-Term Glossary + BM25", m_gloss_bm25["per_query"], round(float(np.mean(gloss_lats_ms)), 4)),
        ("llm_norm_bm25", "LLM Norm (qwen3.8-27b) + BM25", bm25_llm_norm["metrics"]["per_query"], unthrottled_norm_p50_ms),
        ("raw_rom_bge_m3", "Raw Romanized Dense BGE-M3", bge_test["scripts"]["romanized"]["metrics"]["per_query"], 0.0),
        ("dual_phonetic_pure_rrf", "Zero-LLM Dual RRF (Phonetic BM25 + Raw BGE-M3)", m_dual_pure["per_query"], round(float(np.mean(pure_lats_ms)), 4)),
        ("dual_phonetic_glossary_rrf", "Zero-LLM Dual RRF (Phonetic+Gloss BM25 + Raw BGE-M3)", m_dual_gloss["per_query"], round(float(np.mean(gloss_lats_ms)), 4)),
        ("llm_norm_hybrid_rrf", "LLM Norm (qwen3.8-27b) + Hybrid RRF", gpu_llm_norm["stages"]["hybrid_rrf"]["metrics"]["per_query"], unthrottled_norm_p50_ms),
        ("llm_norm_hybrid_rerank", "LLM Norm (qwen3.8-27b) + Hybrid + Reranker", gpu_llm_norm["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"], unthrottled_norm_p50_ms),
        ("ref_native_dev_bm25", "[Ref] Native Devanagari BM25", bm25_test["scripts"]["devanagari"]["metrics"]["per_query"], 0.0),
        ("ref_native_dev_rerank", "[Ref] Native Devanagari Hybrid + Reranker", rerank_test["scripts"]["devanagari"]["metrics"]["per_query"], 0.0),
    ]

    rom_summary_systems: dict[str, Any] = {}
    rom_table_rows: list[list[str]] = []
    pq_map_rom = {k: (lbl, pq) for k, lbl, pq, _ in rom_systems_pq}

    for key, label, pq, trans_ms in rom_systems_pq:
        cis = _ci_block(pq, qids=ans_qids, n_resamples=args.n_resamples, seed=args.seed)
        cis_pure_rom = _ci_block(pq, qids=pure_rom_qids, n_resamples=args.n_resamples, seed=args.seed)
        cis_codemix = _ci_block(pq, qids=codemix_qids, n_resamples=args.n_resamples, seed=args.seed)
        rom_summary_systems[key] = {
            "label": label,
            "translit_or_norm_latency_ms": trans_ms,
            "all_answerable": cis,
            "non_code_mixed_subset": cis_pure_rom,
            "code_mixed_subset": cis_codemix,
        }
        rom_table_rows.append(
            [
                label,
                f"{cis['recall@5']['mean']*100:.2f}% [{cis['recall@5']['ci_low']*100:.1f}, {cis['recall@5']['ci_high']*100:.1f}]",
                f"{cis['ndcg@10']['mean']:.4f} [{cis['ndcg@10']['ci_low']:.3f}, {cis['ndcg@10']['ci_high']:.3f}]",
                f"{cis_pure_rom['ndcg@10']['mean']:.4f} (n={len(pure_rom_qids)})",
                f"{cis_codemix['ndcg@10']['mean']:.4f} (n={len(codemix_qids)})",
            ]
        )

    rom_paired_tests = {
        "phonetic_pure_bm25_vs_raw_bm25": _paired_block(
            pq_map_rom["raw_rom_bm25"][1],
            pq_map_rom["phonetic_pure_bm25"][1],
            label_a=pq_map_rom["raw_rom_bm25"][0],
            label_b=pq_map_rom["phonetic_pure_bm25"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "phonetic_glossary_bm25_vs_phonetic_pure_bm25": _paired_block(
            pq_map_rom["phonetic_pure_bm25"][1],
            pq_map_rom["phonetic_glossary_bm25"][1],
            label_a=pq_map_rom["phonetic_pure_bm25"][0],
            label_b=pq_map_rom["phonetic_glossary_bm25"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "llm_norm_bm25_vs_phonetic_pure_bm25": _paired_block(
            pq_map_rom["phonetic_pure_bm25"][1],
            pq_map_rom["llm_norm_bm25"][1],
            label_a=pq_map_rom["phonetic_pure_bm25"][0],
            label_b=pq_map_rom["llm_norm_bm25"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "dual_phonetic_pure_rrf_vs_raw_bge_m3": _paired_block(
            pq_map_rom["raw_rom_bge_m3"][1],
            pq_map_rom["dual_phonetic_pure_rrf"][1],
            label_a=pq_map_rom["raw_rom_bge_m3"][0],
            label_b=pq_map_rom["dual_phonetic_pure_rrf"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "llm_norm_hybrid_rrf_vs_dual_phonetic_pure_rrf": _paired_block(
            pq_map_rom["dual_phonetic_pure_rrf"][1],
            pq_map_rom["llm_norm_hybrid_rrf"][1],
            label_a=pq_map_rom["dual_phonetic_pure_rrf"][0],
            label_b=pq_map_rom["llm_norm_hybrid_rrf"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
    }

    rom_out = args.results_dir / "romanized_transliteration_ablation_test.json"
    rom_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "non_llm_romanized_transliteration_ablation",
        "eval_file": str(args.eval_file),
        "n_answerable": len(ans_qids),
        "n_non_code_mixed": len(pure_rom_qids),
        "n_code_mixed": len(codemix_qids),
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "norm_latency_diagnostics": norm_latency_diagnostics,
        "systems": rom_summary_systems,
        "paired_tests": rom_paired_tests,
        "sample_transliterations": sample_transliterations,
    }
    rom_out.write_text(json.dumps(rom_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== Part 1: Romanized Transliteration vs. LLM Normalization (test.jsonl, n=206) ===\n")
    print(
        tabulate(
            rom_table_rows,
            headers=["System", "Recall@5 [95% CI]", "nDCG@10 [95% CI]", "Pure-Rom nDCG", "Code-Mixed nDCG"],
            tablefmt="github",
        )
    )
    print(f"\nSaved Romanized transliteration ablation -> {rom_out}")

    # PART 2: Symmetric English -> Nepali Query Translation Ablation
    if not args.translated_en.exists():
        print(
            f"\n[Info] Translated English queries file not found yet ({args.translated_en}).\n"
            "Run scripts/run_english_query_translation.py first, then re-run this script."
        )
        return 0

    trans_en_data = json.loads(args.translated_en.read_text(encoding="utf-8"))
    trans_queries = trans_en_data["queries"]

    trans_en_bm25_ranks: dict[str, list[str]] = {}
    dual_trans_en_rrf_ranks: dict[str, list[str]] = {}
    raw_en_bge_r25_ranks: dict[str, list[str]] = {}
    nostop_en_rrf_ranks: dict[str, list[str]] = {}
    bm25_lats_ms: list[float] = []

    for it in ans_items:
        qid = it["qid"]
        q_ne = trans_queries[qid]["translated_devanagari"]
        t0 = time.perf_counter()
        b_hits = bm25.retrieve(q_ne, top_k=100)
        bm25_lats_ms.append((time.perf_counter() - t0) * 1000.0)
        d_en = dense_bge.retrieve_by_vector(en_vecs[qid_to_idx[qid]], top_k=100)

        raw_en_bge_r25_ranks[qid] = [h.chunk_id for h in d_en[:25]]
        trans_en_bm25_ranks[qid] = [h.chunk_id for h in b_hits[:25]]
        fused = reciprocal_rank_fusion(
            b_hits, d_en, rrf_k=60, drop_zero_score_lexical=True, top_k=25
        )
        dual_trans_en_rrf_ranks[qid] = [h.chunk_id for h in fused]

        # Test whether stripping standard English stopwords rescues Naive RRF on English queries
        q_en_nostop = " ".join(
            w for w in it["query_english"].split()
            if w.lower().strip("?.,;:()[]{}\"'") not in ENGLISH_STOPWORDS
        )
        b_nostop = bm25.retrieve(q_en_nostop, top_k=100) if q_en_nostop else []
        fused_nostop = reciprocal_rank_fusion(
            b_nostop, d_en, rrf_k=60, drop_zero_score_lexical=True, top_k=25
        )
        nostop_en_rrf_ranks[qid] = [h.chunk_id for h in fused_nostop]

    m_raw_en_bge_r25 = evaluate_retrieval(
        eval_items, raw_en_bge_r25_ranks, ks=(1, 5, 10, 25), mrr_k=10, ndcg_k=10
    )
    m_nostop_en_rrf = evaluate_retrieval(
        eval_items, nostop_en_rrf_ranks, ks=(1, 5, 10, 25), mrr_k=10, ndcg_k=10
    )
    m_trans_en_bm25 = evaluate_retrieval(
        eval_items, trans_en_bm25_ranks, ks=(1, 5, 10, 25), mrr_k=10, ndcg_k=10
    )
    m_dual_trans_en = evaluate_retrieval(
        eval_items, dual_trans_en_rrf_ranks, ks=(1, 5, 10, 25), mrr_k=10, ndcg_k=10
    )

    en_systems_pq: list[tuple[str, str, Any, tuple[str, ...]]] = [
        ("raw_en_bm25", "Raw English BM25", bm25_test["scripts"]["english"]["metrics"]["per_query"], METRICS),
        ("raw_en_hybrid_naive", "Raw English Naive Hybrid RRF (BM25 + BGE-M3)", naive_rrf_test["scripts"]["english"]["metrics"]["per_query"], METRICS),
        ("raw_en_hybrid_nostop", "Raw English Stopword-Filtered Naive RRF (No-Stop BM25 + BGE-M3)", m_nostop_en_rrf["per_query"], METRICS_WITH_R25),
        ("raw_en_bge_m3", "Raw English Dense BGE-M3 (= Script-Aware RRF)", m_raw_en_bge_r25["per_query"], METRICS_WITH_R25),
        ("trans_en_bm25", "Translated-EN (qwen3.8-27b) + BM25", m_trans_en_bm25["per_query"], METRICS_WITH_R25),
        ("dual_trans_en_bm25_raw_bge_rrf", "Dual Cross-Lingual RRF (Trans-EN BM25 + Raw-EN BGE-M3)", m_dual_trans_en["per_query"], METRICS_WITH_R25),
        ("raw_en_hybrid_rerank", "Raw English Script-Aware + bge-reranker-v2-m3", rerank_test["scripts"]["english"]["metrics"]["per_query"], METRICS),
        ("ref_rom_norm_bm25", "[Ref] Romanized Norm (qwen3.8-27b) + BM25", bm25_llm_norm["metrics"]["per_query"], METRICS),
        ("ref_rom_norm_rerank", "[Ref] Romanized Norm + Hybrid + Reranker", gpu_llm_norm["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"], METRICS),
        ("ref_native_dev_bm25", "[Ref] Native Devanagari BM25", bm25_test["scripts"]["devanagari"]["metrics"]["per_query"], METRICS),
        ("ref_native_dev_rerank", "[Ref] Native Devanagari Hybrid + Reranker", rerank_test["scripts"]["devanagari"]["metrics"]["per_query"], METRICS),
    ]

    en_summary_systems: dict[str, Any] = {}
    en_table_rows: list[list[str]] = []
    pq_map_en = {k: (lbl, pq) for k, lbl, pq, _ in en_systems_pq}

    for key, label, pq, m_tuple in en_systems_pq:
        cis = _ci_block(pq, qids=ans_qids, metrics=m_tuple, n_resamples=args.n_resamples, seed=args.seed)
        en_summary_systems[key] = {"label": label, "metrics": cis}
        en_table_rows.append(
            [
                label,
                f"{cis['recall@5']['mean']*100:.2f}% [{cis['recall@5']['ci_low']*100:.1f}, {cis['recall@5']['ci_high']*100:.1f}]",
                f"{cis['mrr@10']['mean']:.4f} [{cis['mrr@10']['ci_low']:.3f}, {cis['mrr@10']['ci_high']:.3f}]",
                f"{cis['ndcg@10']['mean']:.4f} [{cis['ndcg@10']['ci_low']:.3f}, {cis['ndcg@10']['ci_high']:.3f}]",
            ]
        )

    en_paired_tests = {
        "trans_en_bm25_vs_raw_en_bm25": _paired_block(
            pq_map_en["raw_en_bm25"][1],
            pq_map_en["trans_en_bm25"][1],
            label_a=pq_map_en["raw_en_bm25"][0],
            label_b=pq_map_en["trans_en_bm25"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "trans_en_bm25_vs_raw_en_bge_m3": _paired_block(
            pq_map_en["raw_en_bge_m3"][1],
            pq_map_en["trans_en_bm25"][1],
            label_a=pq_map_en["raw_en_bge_m3"][0],
            label_b=pq_map_en["trans_en_bm25"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "dual_trans_en_rrf_vs_raw_en_bge_m3": _paired_block(
            pq_map_en["raw_en_bge_m3"][1],
            pq_map_en["dual_trans_en_bm25_raw_bge_rrf"][1],
            label_a=pq_map_en["raw_en_bge_m3"][0],
            label_b=pq_map_en["dual_trans_en_bm25_raw_bge_rrf"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "dual_trans_en_rrf_vs_raw_en_hybrid_rerank": _paired_block(
            pq_map_en["raw_en_hybrid_rerank"][1],
            pq_map_en["dual_trans_en_bm25_raw_bge_rrf"][1],
            label_a=pq_map_en["raw_en_hybrid_rerank"][0],
            label_b=pq_map_en["dual_trans_en_bm25_raw_bge_rrf"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "trans_en_bm25_vs_rom_norm_bm25": _paired_block(
            pq_map_en["ref_rom_norm_bm25"][1],
            pq_map_en["trans_en_bm25"][1],
            label_a=pq_map_en["ref_rom_norm_bm25"][0],
            label_b=pq_map_en["trans_en_bm25"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "nostop_naive_rrf_vs_raw_en_bge_m3": _paired_block(
            pq_map_en["raw_en_bge_m3"][1],
            pq_map_en["raw_en_hybrid_nostop"][1],
            label_a=pq_map_en["raw_en_bge_m3"][0],
            label_b=pq_map_en["raw_en_hybrid_nostop"][0],
            qids=ans_qids,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
    }

    en_out = args.results_dir / "english_translation_ablation_test.json"
    en_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "symmetric_english_to_nepali_query_translation_ablation",
        "eval_file": str(args.eval_file),
        "translation_file": str(args.translated_en),
        "translation_diagnostics": trans_en_data.get("diagnostics", {}),
        "avg_bm25_ms": round(float(np.mean(bm25_lats_ms)), 2),
        "n_answerable": len(ans_qids),
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "systems": en_summary_systems,
        "paired_tests": en_paired_tests,
    }
    en_out.write_text(json.dumps(en_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== Part 2: English -> Nepali Query Translation Ablation (test.jsonl, n=206) ===\n")
    print(
        tabulate(
            en_table_rows,
            headers=["System", "Recall@5 [95% CI]", "MRR@10 [95% CI]", "nDCG@10 [95% CI]"],
            tablefmt="github",
        )
    )
    print(f"\nSaved English query translation ablation -> {en_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
