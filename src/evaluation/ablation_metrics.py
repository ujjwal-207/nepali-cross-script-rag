"""Evaluation metrics for orthographic robustness and parallel-corpus leakage ablations.

Provides two objective, code-computed ablation suites with paired bootstrap
95% confidence intervals and two-sided p-values (reusing ``src.evaluation.significance``):

  1. **Orthographic Robustness Ablation** (``evaluate_orthographic_robustness``):
     Measures retrieval stability across natural Romanized Nepali spelling
     variants (base ``query_romanized`` + ``query_romanized_variants``) per query:
       - Within-query ``ndcg@10`` mean, worst-case (min), max, std, variance, range
       - Within-query ``recall@5`` mean, min, range
       - Top-1 rank-flip rate (any flip across variants + pairwise flip rate)
       - Mean pairwise Top-5 Jaccard overlap across spelling variants

  2. **Parallel-Corpus Leakage Ablation** (``evaluate_leakage_ablation``):
     Compares English-query retrieval on ``languages=("ne",)`` (1,336 chunks)
     vs. ``languages=None`` (1,394 chunks, adding 58 ``nrb_mp_2082_83_en`` chunks):
       - Framing 1 (Strict Nepali-gold & English-chunk Hijack): exact impact on
         strict Nepali-gold ``ndcg@10`` / ``recall@5`` / ``mrr@10`` plus
         ``en_in_top1``, ``en_in_top5``, ``en_in_top10``, and mean EN chunks in
         Top-5/Top-10, stratified into All (206), Parallel MP (9), and Non-MP (197).
       - Framing 2 (Parallel-Equivalent Document-Level Inflation): treats
         ``nrb_mp_2082_83_en`` as a parallel-equivalent document match for
         ``nrb_mp_2082_83_ne`` queries to quantify monolingual-shortcut inflation
         in mixed-language corpora.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from src.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from src.evaluation.significance import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_ci,
    paired_bootstrap_test,
)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def _ci_dict(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    ci = bootstrap_ci(values, n_resamples=n_resamples, seed=seed)
    return {
        "mean": round(ci.mean, 6),
        "ci_low": round(ci.ci_low, 6),
        "ci_high": round(ci.ci_high, 6),
        "n_queries": ci.n_queries,
    }


def compute_query_orthographic_stability(
    eval_item: Mapping[str, Any],
    variant_rankings: Sequence[Sequence[str]],
    *,
    include_acceptable: bool = True,
) -> dict[str, Any]:
    """Compute within-query orthographic stability across >=2 spelling variants."""
    if len(variant_rankings) < 2:
        raise ValueError(
            f"Expected >= 2 spelling variant rankings for qid={eval_item.get('qid')!r}, "
            f"got {len(variant_rankings)}."
        )

    gold_ids = eval_item["gold_chunk_ids"]
    acc_ids = eval_item.get("acceptable_chunk_ids", []) if include_acceptable else []
    evidence_mode = eval_item.get("evidence_mode", "single")

    ndcgs: list[float] = []
    recalls5: list[float] = []
    recalls1: list[float] = []
    mrrs10: list[float] = []
    top1_ids: list[str] = []
    top5_lists: list[list[str]] = []

    for ranking in variant_rankings:
        ndcgs.append(ndcg_at_k(ranking, gold_ids, 10, acceptable_ids=acc_ids))
        recalls5.append(
            recall_at_k(
                ranking,
                gold_ids,
                5,
                acceptable_ids=acc_ids,
                evidence_mode=evidence_mode,
            )
        )
        recalls1.append(
            recall_at_k(
                ranking,
                gold_ids,
                1,
                acceptable_ids=acc_ids,
                evidence_mode=evidence_mode,
            )
        )
        mrrs10.append(mrr_at_k(ranking, gold_ids, 10, acceptable_ids=acc_ids))
        top1_ids.append(ranking[0] if ranking else "")
        top5_lists.append(list(ranking[:5]))

    ndcg_arr = np.asarray(ndcgs, dtype=np.float64)
    r5_arr = np.asarray(recalls5, dtype=np.float64)

    pairs = list(itertools.combinations(range(len(variant_rankings)), 2))
    top1_any_flip = 1.0 if len(set(top1_ids)) > 1 else 0.0
    top1_pairwise_flip = (
        sum(1.0 for i, j in pairs if top1_ids[i] != top1_ids[j]) / len(pairs)
    )
    top5_jaccard = (
        sum(_jaccard(top5_lists[i], top5_lists[j]) for i, j in pairs) / len(pairs)
    )

    return {
        "qid": eval_item["qid"],
        "question_type": eval_item.get("question_type"),
        "source_authority": eval_item.get("source_authority"),
        "num_spellings": len(variant_rankings),
        "per_spelling": {
            "ndcg@10": [round(x, 6) for x in ndcgs],
            "recall@5": [round(x, 6) for x in recalls5],
            "recall@1": [round(x, 6) for x in recalls1],
            "mrr@10": [round(x, 6) for x in mrrs10],
            "top1_chunk_id": top1_ids,
        },
        "ndcg_mean": float(ndcg_arr.mean()),
        "ndcg_min": float(ndcg_arr.min()),
        "ndcg_max": float(ndcg_arr.max()),
        "ndcg_std": float(ndcg_arr.std(ddof=0)),
        "ndcg_var": float(ndcg_arr.var(ddof=0)),
        "ndcg_range": float(ndcg_arr.max() - ndcg_arr.min()),
        "recall5_mean": float(r5_arr.mean()),
        "recall5_min": float(r5_arr.min()),
        "recall5_range": float(r5_arr.max() - r5_arr.min()),
        "recall1_mean": float(np.mean(recalls1)),
        "mrr10_mean": float(np.mean(mrrs10)),
        "top1_flip": top1_any_flip,
        "top1_pairwise_flip_rate": float(top1_pairwise_flip),
        "top5_jaccard_mean": float(top5_jaccard),
    }


def evaluate_orthographic_robustness(
    eval_items: Sequence[Mapping[str, Any]],
    rankings_by_qid_variants: Mapping[str, Sequence[Sequence[str]]],
    *,
    include_acceptable: bool = True,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate orthographic robustness for one retrieval system across all variant items."""
    per_query: dict[str, dict[str, Any]] = {}
    ordered_qids: list[str] = []

    for item in eval_items:
        if item.get("question_type") == "unanswerable" or item.get("evidence_mode") == "none":
            continue
        if not item.get("query_romanized_variants"):
            continue
        qid = item["qid"]
        if qid not in rankings_by_qid_variants:
            raise KeyError(f"Missing variant rankings for qid={qid!r}")
        per_query[qid] = compute_query_orthographic_stability(
            item,
            rankings_by_qid_variants[qid],
            include_acceptable=include_acceptable,
        )
        ordered_qids.append(qid)

    if not ordered_qids:
        raise ValueError("No answerable items with query_romanized_variants found.")

    metric_keys = [
        "ndcg_mean",
        "ndcg_min",
        "ndcg_max",
        "ndcg_std",
        "ndcg_var",
        "ndcg_range",
        "recall5_mean",
        "recall5_min",
        "recall5_range",
        "recall1_mean",
        "mrr10_mean",
        "top1_flip",
        "top1_pairwise_flip_rate",
        "top5_jaccard_mean",
    ]
    summary = {
        key: _ci_dict(
            [per_query[q][key] for q in ordered_qids],
            n_resamples=n_resamples,
            seed=seed,
        )
        for key in metric_keys
    }

    # Per-spelling-slot breakdown (0=base, 1=variant_1, 2=variant_2)
    n_slots = min(per_query[q]["num_spellings"] for q in ordered_qids)
    slot_names = ["base"] + [f"variant_{i}" for i in range(1, n_slots)]
    by_slot: dict[str, dict[str, Any]] = {}
    for slot_idx, slot_name in enumerate(slot_names):
        by_slot[slot_name] = {
            "ndcg@10": _ci_dict(
                [per_query[q]["per_spelling"]["ndcg@10"][slot_idx] for q in ordered_qids],
                n_resamples=n_resamples,
                seed=seed,
            ),
            "recall@5": _ci_dict(
                [per_query[q]["per_spelling"]["recall@5"][slot_idx] for q in ordered_qids],
                n_resamples=n_resamples,
                seed=seed,
            ),
            "mrr@10": _ci_dict(
                [per_query[q]["per_spelling"]["mrr@10"][slot_idx] for q in ordered_qids],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }

    return {
        "n_queries": len(ordered_qids),
        "n_spellings_per_query": n_slots,
        "summary": summary,
        "by_spelling_slot": by_slot,
        "per_query": per_query,
    }


def compare_orthographic_systems(
    result_a: Mapping[str, Any],
    result_b: Mapping[str, Any],
    *,
    system_a: str,
    system_b: str,
    metrics: Sequence[str] = (
        "ndcg_mean",
        "ndcg_min",
        "ndcg_range",
        "ndcg_std",
        "top1_flip",
        "top5_jaccard_mean",
    ),
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run paired bootstrap tests comparing System B vs. System A on stability metrics."""
    pq_a = result_a["per_query"]
    pq_b = result_b["per_query"]
    qids = sorted(set(pq_a.keys()) & set(pq_b.keys()))
    if len(qids) != len(pq_a) or len(qids) != len(pq_b):
        raise ValueError("Mismatched query IDs between systems being compared.")

    comparisons: dict[str, Any] = {}
    for metric in metrics:
        scores_a = [pq_a[q][metric] for q in qids]
        scores_b = [pq_b[q][metric] for q in qids]
        res = paired_bootstrap_test(
            scores_a,
            scores_b,
            metric=metric,
            system_a=system_a,
            system_b=system_b,
            n_resamples=n_resamples,
            seed=seed,
        )
        comparisons[metric] = asdict(res)
    return comparisons


def _doc_level_metrics(
    ranking: Sequence[str],
    target_doc_ids: set[str],
    chunk_to_doc: Mapping[str, str],
) -> dict[str, float]:
    """Compute document-level Hit@1, Hit@5, Hit@10, and MRR@10."""
    doc_ranks = [chunk_to_doc.get(cid, "") for cid in ranking[:10]]
    hit1 = 1.0 if (doc_ranks and doc_ranks[0] in target_doc_ids) else 0.0
    hit5 = 1.0 if any(d in target_doc_ids for d in doc_ranks[:5]) else 0.0
    hit10 = 1.0 if any(d in target_doc_ids for d in doc_ranks[:10]) else 0.0
    mrr10 = 0.0
    for rank, d in enumerate(doc_ranks[:10], start=1):
        if d in target_doc_ids:
            mrr10 = 1.0 / rank
            break
    return {
        "doc_hit@1": hit1,
        "doc_hit@5": hit5,
        "doc_hit@10": hit10,
        "doc_mrr@10": mrr10,
    }


def evaluate_leakage_ablation(
    eval_items: Sequence[Mapping[str, Any]],
    rankings_ne_only: Mapping[str, Sequence[str]],
    rankings_all_langs: Mapping[str, Sequence[str]],
    chunk_meta: Mapping[str, Mapping[str, Any]],
    *,
    parallel_doc_map: Mapping[str, str] | None = None,
    include_acceptable: bool = True,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate parallel-corpus leakage for one retriever on English queries.

    Args:
        eval_items: Eval records (unanswerable items are automatically skipped).
        rankings_ne_only: English-query rankings on ``languages=("ne",)`` (1,336 chunks).
        rankings_all_langs: English-query rankings on ``languages=None`` (1,394 chunks).
        chunk_meta: Mapping ``chunk_id -> {"doc_id": ..., "language": ...}``.
        parallel_doc_map: Mapping ``ne_doc_id -> en_parallel_doc_id`` (defaults to
            ``{"nrb_mp_2082_83_ne": "nrb_mp_2082_83_en"}``).
    """
    if parallel_doc_map is None:
        parallel_doc_map = {"nrb_mp_2082_83_ne": "nrb_mp_2082_83_en"}

    en_parallel_docs = set(parallel_doc_map.values())
    chunk_to_doc = {cid: str(meta.get("doc_id", "")) for cid, meta in chunk_meta.items()}
    chunk_to_lang = {cid: str(meta.get("language", "")) for cid, meta in chunk_meta.items()}

    answerable = [
        item
        for item in eval_items
        if item.get("question_type") != "unanswerable"
        and item.get("evidence_mode") != "none"
    ]

    # Partition into parallel-doc queries (e.g. 9 NRB MP queries) vs non-parallel queries (197)
    parallel_ne_docs = set(parallel_doc_map.keys())
    subsets: dict[str, list[Mapping[str, Any]]] = {
        "all_answerable": answerable,
        "parallel_mp_queries": [
            it
            for it in answerable
            if any(chunk_to_doc.get(cid) in parallel_ne_docs for cid in it["gold_chunk_ids"])
        ],
        "non_mp_queries": [
            it
            for it in answerable
            if not any(chunk_to_doc.get(cid) in parallel_ne_docs for cid in it["gold_chunk_ids"])
        ],
    }

    out_subsets: dict[str, Any] = {}
    for subset_name, items in subsets.items():
        if not items:
            continue
        qids = [it["qid"] for it in items]

        # 1. Strict Nepali-gold chunk-level retrieval metrics
        eval_ne = evaluate_retrieval(
            items,
            rankings_ne_only,
            ks=(1, 5, 10),
            include_acceptable=include_acceptable,
        )
        eval_all = evaluate_retrieval(
            items,
            rankings_all_langs,
            ks=(1, 5, 10),
            include_acceptable=include_acceptable,
        )

        strict_metrics = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]
        strict_ne_ci = {}
        strict_all_ci = {}
        strict_paired = {}
        for m in strict_metrics:
            vec_ne = [eval_ne["per_query"][q]["metrics"][m] for q in qids]
            vec_all = [eval_all["per_query"][q]["metrics"][m] for q in qids]
            strict_ne_ci[m] = _ci_dict(vec_ne, n_resamples=n_resamples, seed=seed)
            strict_all_ci[m] = _ci_dict(vec_all, n_resamples=n_resamples, seed=seed)
            strict_paired[m] = asdict(
                paired_bootstrap_test(
                    vec_ne,
                    vec_all,
                    metric=m,
                    system_a="ne_only",
                    system_b="all_langs",
                    n_resamples=n_resamples,
                    seed=seed,
                )
            )

        # 2. English-chunk hijack / infiltration metrics under all_langs
        en_top1: list[float] = []
        en_top5: list[float] = []
        en_top10: list[float] = []
        en_cnt5: list[float] = []
        en_cnt10: list[float] = []

        # 3. Document-level parallel-equivalent inflation metrics
        doc_ne_rows: list[dict[str, float]] = []
        doc_all_rows: list[dict[str, float]] = []

        for it in items:
            qid = it["qid"]
            r_ne = rankings_ne_only[qid]
            r_all = rankings_all_langs[qid]

            is_en_flags = [
                1
                if (
                    chunk_to_lang.get(cid) == "en"
                    or chunk_to_doc.get(cid) in en_parallel_docs
                )
                else 0
                for cid in r_all[:10]
            ]
            en_top1.append(1.0 if (is_en_flags and is_en_flags[0] == 1) else 0.0)
            en_top5.append(1.0 if any(is_en_flags[:5]) else 0.0)
            en_top10.append(1.0 if any(is_en_flags[:10]) else 0.0)
            en_cnt5.append(float(sum(is_en_flags[:5])))
            en_cnt10.append(float(sum(is_en_flags[:10])))

            gold_docs = {chunk_to_doc.get(cid, "") for cid in it["gold_chunk_ids"]} - {""}
            parallel_equiv_docs = set(gold_docs)
            for gd in gold_docs:
                if gd in parallel_doc_map:
                    parallel_equiv_docs.add(parallel_doc_map[gd])

            doc_ne_rows.append(_doc_level_metrics(r_ne, gold_docs, chunk_to_doc))
            doc_all_rows.append(_doc_level_metrics(r_all, parallel_equiv_docs, chunk_to_doc))

        hijack_summary = {
            "en_in_top1_rate": _ci_dict(en_top1, n_resamples=n_resamples, seed=seed),
            "en_in_top5_rate": _ci_dict(en_top5, n_resamples=n_resamples, seed=seed),
            "en_in_top10_rate": _ci_dict(en_top10, n_resamples=n_resamples, seed=seed),
            "mean_en_chunks_in_top5": _ci_dict(en_cnt5, n_resamples=n_resamples, seed=seed),
            "mean_en_chunks_in_top10": _ci_dict(en_cnt10, n_resamples=n_resamples, seed=seed),
        }

        doc_metrics = ["doc_hit@1", "doc_hit@5", "doc_hit@10", "doc_mrr@10"]
        doc_ne_ci = {}
        doc_all_ci = {}
        doc_paired = {}
        for dm in doc_metrics:
            v_ne = [row[dm] for row in doc_ne_rows]
            v_all = [row[dm] for row in doc_all_rows]
            doc_ne_ci[dm] = _ci_dict(v_ne, n_resamples=n_resamples, seed=seed)
            doc_all_ci[dm] = _ci_dict(v_all, n_resamples=n_resamples, seed=seed)
            doc_paired[dm] = asdict(
                paired_bootstrap_test(
                    v_ne,
                    v_all,
                    metric=dm,
                    system_a="ne_only_doc",
                    system_b="all_langs_parallel_equiv_doc",
                    n_resamples=n_resamples,
                    seed=seed,
                )
            )

        out_subsets[subset_name] = {
            "n_queries": len(items),
            "strict_nepali_gold": {
                "ne_only": strict_ne_ci,
                "all_langs": strict_all_ci,
                "paired_test_all_vs_ne": strict_paired,
            },
            "english_chunk_hijack_under_all_langs": hijack_summary,
            "parallel_equivalent_doc_level": {
                "ne_only": doc_ne_ci,
                "all_langs_parallel_equiv": doc_all_ci,
                "paired_test_all_vs_ne": doc_paired,
            },
        }

    return {
        "parallel_doc_map": dict(parallel_doc_map),
        "subsets": out_subsets,
    }
