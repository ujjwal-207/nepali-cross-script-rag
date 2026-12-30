"""Standard Information Retrieval (IR) evaluation metrics for NEPSE Cross-Script RAG.

Implements objective, code-computed ranking metrics:
  - Recall@k (evidence-mode-aware: single-evidence vs. multi-clause synthesis)
  - Hit@k (Success@k: whether at least one relevant chunk appears in top-k)
  - AllGold@k (strict completeness: whether all gold_chunk_ids appear in top-k)
  - MRR@k (Mean Reciprocal Rank at cutoff k)
  - nDCG@k (TREC/BEIR binary Normalized Discounted Cumulative Gain at cutoff k)

Design notes:
  - Unanswerable queries (evidence_mode == "none" or question_type == "unanswerable")
    have no gold chunks and are excluded from retrieval ranking metrics; counts of
    evaluated vs. skipped items are explicitly reported.
  - Duplicate chunk IDs in a retrieved ranking are deduplicated (preserving first
    occurrence) so a buggy retriever cannot inflate Recall@k or DCG@k.
  - Both ``include_acceptable=True`` (default: treats verified equivalent overlap
    chunks in ``acceptable_chunk_ids`` as relevant) and ``include_acceptable=False``
    (strict ``gold_chunk_ids`` only) are supported.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    """Deduplicate retrieved chunk IDs while preserving ranking order."""
    seen: set[str] = set()
    out: list[str] = []
    for cid in ids:
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def _resolve_relevant_set(
    gold_ids: Iterable[str],
    acceptable_ids: Iterable[str] | None = None,
) -> tuple[set[str], set[str]]:
    gold_set = set(gold_ids)
    if not gold_set:
        raise ValueError("gold_ids must be non-empty for retrieval ranking metrics.")
    acc_set = set(acceptable_ids) if acceptable_ids is not None else set()
    return gold_set, gold_set | acc_set


def hit_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Iterable[str],
    k: int,
    *,
    acceptable_ids: Iterable[str] | None = None,
) -> float:
    """Return 1.0 if at least one relevant chunk appears in retrieved_ids[:k], else 0.0."""
    _validate_k(k)
    _, relevant = _resolve_relevant_set(gold_ids, acceptable_ids)
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    return 1.0 if any(cid in relevant for cid in top_k) else 0.0


def all_gold_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Iterable[str],
    k: int,
) -> float:
    """Return 1.0 if every primary gold_chunk_id appears in retrieved_ids[:k], else 0.0."""
    _validate_k(k)
    gold_set, _ = _resolve_relevant_set(gold_ids)
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return 1.0 if gold_set.issubset(top_k) else 0.0


def recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Iterable[str],
    k: int,
    *,
    acceptable_ids: Iterable[str] | None = None,
    evidence_mode: str = "single",
) -> float:
    """Compute evidence-mode-aware Recall@k in [0.0, 1.0].

    - ``evidence_mode == "single"``: any single chunk in ``gold_ids | acceptable_ids``
      contains the complete answer, so Recall@k is 1.0 if at least one relevant chunk
      is in top-k, else 0.0.
    - ``evidence_mode == "multi_clause"``: all ``len(gold_ids)`` clauses are required,
      so Recall@k = min(|top_k ∩ relevant|, |gold_ids|) / |gold_ids|.
    """
    _validate_k(k)
    if evidence_mode not in {"single", "multi_clause"}:
        raise ValueError(
            f"evidence_mode must be 'single' or 'multi_clause', got {evidence_mode!r}"
        )
    gold_set, relevant = _resolve_relevant_set(gold_ids, acceptable_ids)
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]

    if evidence_mode == "single":
        return 1.0 if any(cid in relevant for cid in top_k) else 0.0

    hits = sum(1 for cid in top_k if cid in relevant)
    return min(hits, len(gold_set)) / len(gold_set)


def mrr_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Iterable[str],
    k: int = 10,
    *,
    acceptable_ids: Iterable[str] | None = None,
) -> float:
    """Compute Reciprocal Rank at cutoff k: 1 / rank of first relevant chunk, else 0.0."""
    _validate_k(k)
    _, relevant = _resolve_relevant_set(gold_ids, acceptable_ids)
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Iterable[str],
    k: int = 10,
    *,
    acceptable_ids: Iterable[str] | None = None,
) -> float:
    """Compute standard binary TREC/BEIR nDCG@k in [0.0, 1.0].

    Uses binary relevance rel(d) = 1 if d in (gold_ids | acceptable_ids) else 0:
        DCG@k  = sum_{i=1..k} rel_i / log2(i + 1)
        IDCG@k = sum_{i=1..min(|R|, k)} 1 / log2(i + 1)
        nDCG@k = DCG@k / IDCG@k
    """
    _validate_k(k)
    _, relevant = _resolve_relevant_set(gold_ids, acceptable_ids)
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]

    dcg = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _aggregate_metric_rows(
    rows: Sequence[Mapping[str, float]],
    metric_names: Sequence[str],
) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {name: 0.0 for name in metric_names}
    return {
        name: sum(row[name] for row in rows) / n
        for name in metric_names
    }


def evaluate_retrieval(
    eval_items: Sequence[Mapping[str, Any]],
    rankings_by_qid: Mapping[str, Sequence[str]],
    *,
    ks: Sequence[int] = (1, 3, 5, 10, 20),
    mrr_k: int = 10,
    ndcg_k: int = 10,
    include_acceptable: bool = True,
) -> dict[str, Any]:
    """Evaluate retrieval rankings across an evaluation split.

    Args:
        eval_items: Sequence of eval records following data/eval/schema.json.
        rankings_by_qid: Mapping from ``qid`` to ordered retrieved ``chunk_id`` list.
        ks: Cutoffs for Recall@k and Hit@k.
        mrr_k: Cutoff for MRR@k (default 10).
        ndcg_k: Cutoff for nDCG@k (default 10).
        include_acceptable: Whether ``acceptable_chunk_ids`` count as relevant.

    Returns:
        Dictionary with ``summary``, ``counts``, ``per_query``, and group ``breakdowns``
        (by ``question_type``, ``source_authority``, ``difficulty``, ``evidence_mode``).
    """
    for k in ks:
        _validate_k(k)
    _validate_k(mrr_k)
    _validate_k(ndcg_k)

    metric_names: list[str] = []
    for k in ks:
        metric_names.append(f"recall@{k}")
    for k in ks:
        metric_names.append(f"hit@{k}")
    metric_names.append(f"mrr@{mrr_k}")
    metric_names.append(f"ndcg@{ndcg_k}")

    per_query: dict[str, dict[str, Any]] = {}
    metric_rows: list[dict[str, float]] = []
    grouped: dict[str, dict[str, list[dict[str, float]]]] = {
        "question_type": defaultdict(list),
        "source_authority": defaultdict(list),
        "difficulty": defaultdict(list),
        "evidence_mode": defaultdict(list),
    }

    skipped_unanswerable = 0
    missing_rankings: list[str] = []

    for item in eval_items:
        qid = item["qid"]
        evidence_mode = item.get("evidence_mode", "single")
        question_type = item.get("question_type", "factual")
        gold_ids = item.get("gold_chunk_ids", [])

        if evidence_mode == "none" or question_type == "unanswerable" or not gold_ids:
            skipped_unanswerable += 1
            continue

        if qid not in rankings_by_qid:
            missing_rankings.append(qid)
            continue

        retrieved = rankings_by_qid[qid]
        acceptable_ids = item.get("acceptable_chunk_ids", []) if include_acceptable else []

        scores: dict[str, float] = {}
        for k in ks:
            scores[f"recall@{k}"] = recall_at_k(
                retrieved,
                gold_ids,
                k,
                acceptable_ids=acceptable_ids,
                evidence_mode=evidence_mode,
            )
            scores[f"hit@{k}"] = hit_at_k(
                retrieved,
                gold_ids,
                k,
                acceptable_ids=acceptable_ids,
            )
        scores[f"mrr@{mrr_k}"] = mrr_at_k(
            retrieved,
            gold_ids,
            mrr_k,
            acceptable_ids=acceptable_ids,
        )
        scores[f"ndcg@{ndcg_k}"] = ndcg_at_k(
            retrieved,
            gold_ids,
            ndcg_k,
            acceptable_ids=acceptable_ids,
        )

        # Track first relevant rank (1-indexed, or None if not found in returned ranking)
        relevant = set(gold_ids) | set(acceptable_ids)
        first_rank: int | None = None
        for rank, cid in enumerate(_dedupe_preserve_order(retrieved), start=1):
            if cid in relevant:
                first_rank = rank
                break

        per_query[qid] = {
            "qid": qid,
            "question_type": question_type,
            "source_authority": item.get("source_authority"),
            "difficulty": item.get("difficulty"),
            "evidence_mode": evidence_mode,
            "gold_chunk_ids": list(gold_ids),
            "acceptable_chunk_ids": list(acceptable_ids),
            "first_relevant_rank": first_rank,
            "metrics": scores,
        }
        metric_rows.append(scores)

        for field_name in grouped:
            val = str(item.get(field_name, "unknown"))
            grouped[field_name][val].append(scores)

    if missing_rankings:
        raise KeyError(
            f"Missing rankings for {len(missing_rankings)} answerable qids: "
            f"{missing_rankings[:5]}"
        )

    breakdowns: dict[str, dict[str, Any]] = {}
    for field_name, buckets in grouped.items():
        breakdowns[field_name] = {
            bucket_key: {
                "count": len(bucket_rows),
                "metrics": _aggregate_metric_rows(bucket_rows, metric_names),
            }
            for bucket_key, bucket_rows in sorted(buckets.items())
        }

    return {
        "counts": {
            "total_items": len(eval_items),
            "evaluated_answerable": len(metric_rows),
            "skipped_unanswerable": skipped_unanswerable,
        },
        "config": {
            "ks": list(ks),
            "mrr_k": mrr_k,
            "ndcg_k": ndcg_k,
            "include_acceptable": include_acceptable,
        },
        "summary": _aggregate_metric_rows(metric_rows, metric_names),
        "breakdowns": breakdowns,
        "per_query": per_query,
    }
