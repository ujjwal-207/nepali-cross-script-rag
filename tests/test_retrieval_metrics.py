"""Unit tests for src.evaluation.retrieval_metrics with hand-worked numerical examples."""

from __future__ import annotations

import math
import pytest

from src.evaluation.retrieval_metrics import (
    all_gold_at_k,
    evaluate_retrieval,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_recall_single_mode_and_acceptable():
    retrieved = ["c1", "c2", "c3", "c4"]
    # Primary gold at rank 3
    assert recall_at_k(retrieved, ["c3"], k=1, evidence_mode="single") == 0.0
    assert recall_at_k(retrieved, ["c3"], k=3, evidence_mode="single") == 1.0

    # Equivalent acceptable overlap chunk at rank 2 satisfies single-evidence recall
    assert (
        recall_at_k(
            retrieved,
            ["c9"],
            k=2,
            acceptable_ids=["c2"],
            evidence_mode="single",
        )
        == 1.0
    )
    # Retrieving gold without also retrieving acceptable neighbor still gets 1.0 (not 0.5)
    assert (
        recall_at_k(
            ["c1", "c99"],
            ["c1"],
            k=1,
            acceptable_ids=["c2"],
            evidence_mode="single",
        )
        == 1.0
    )


def test_recall_multi_clause_mode():
    retrieved = ["c1", "c2", "c3", "c4"]
    # 1 of 2 gold chunks in top-2, 2 of 2 in top-4
    assert recall_at_k(retrieved, ["c2", "c4"], k=2, evidence_mode="multi_clause") == 0.5
    assert recall_at_k(retrieved, ["c2", "c4"], k=4, evidence_mode="multi_clause") == 1.0
    # Capped at 1.0 even if both gold and acceptable overlap chunks appear
    assert (
        recall_at_k(
            ["c1", "c2", "c3"],
            ["c1", "c2"],
            k=3,
            acceptable_ids=["c3"],
            evidence_mode="multi_clause",
        )
        == 1.0
    )


def test_mrr_at_k_hand_worked():
    assert mrr_at_k(["c1", "c2", "c3"], ["c1"], k=10) == pytest.approx(1.0)
    assert mrr_at_k(["c1", "c2", "c3"], ["c2"], k=10) == pytest.approx(0.5)
    assert mrr_at_k(["c1", "c2", "c3"], ["c3"], k=2) == pytest.approx(0.0)
    assert mrr_at_k(["c1", "c2", "c3"], ["c3"], k=3) == pytest.approx(1.0 / 3.0)
    # Acceptable chunk at rank 2 gives 1/2
    assert mrr_at_k(["c1", "c2", "c3"], ["c9"], k=10, acceptable_ids=["c2"]) == pytest.approx(
        0.5
    )


def test_ndcg_at_k_hand_worked():
    # Single relevant doc at rank 1 -> DCG = 1/log2(2) = 1.0, IDCG = 1.0 -> nDCG = 1.0
    assert ndcg_at_k(["c1", "c2", "c3"], ["c1"], k=3) == pytest.approx(1.0)

    # Single relevant doc at rank 3 -> DCG = 1/log2(4) = 0.5, IDCG = 1.0 -> nDCG = 0.5
    assert ndcg_at_k(["c1", "c2", "c3"], ["c3"], k=3) == pytest.approx(0.5)

    # Two relevant docs at ranks 1 and 3:
    # DCG = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
    # IDCG = 1/log2(2) + 1/log2(3) = 1.0 + 1/log2(3)
    expected = (1.0 + 0.5) / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(["c1", "c2", "c3"], ["c1", "c3"], k=3) == pytest.approx(expected)

    # No hits -> 0.0
    assert ndcg_at_k(["c1", "c2"], ["c9"], k=2) == pytest.approx(0.0)


def test_duplicate_retrieved_ids_cannot_inflate_metrics():
    # Buggy retriever returns the same gold chunk twice
    assert recall_at_k(["c1", "c1", "c2"], ["c1", "c3"], k=2, evidence_mode="multi_clause") == 0.5
    assert ndcg_at_k(["c1", "c1"], ["c1", "c2"], k=2) == pytest.approx(
        1.0 / (1.0 + 1.0 / math.log2(3))
    )
    assert hit_at_k(["c1", "c1"], ["c1"], k=1) == 1.0
    assert all_gold_at_k(["c1", "c1"], ["c1", "c2"], k=2) == 0.0


def test_evaluate_retrieval_skips_unanswerable_and_aggregates():
    eval_items = [
        {
            "qid": "q_0001",
            "question_type": "factual",
            "source_authority": "NRB",
            "difficulty": "easy",
            "evidence_mode": "single",
            "gold_chunk_ids": ["c1"],
            "acceptable_chunk_ids": [],
        },
        {
            "qid": "q_0002",
            "question_type": "multi_clause",
            "source_authority": "SEBON",
            "difficulty": "hard",
            "evidence_mode": "multi_clause",
            "gold_chunk_ids": ["c2", "c3"],
            "acceptable_chunk_ids": [],
        },
        {
            "qid": "q_0003",
            "question_type": "unanswerable",
            "source_authority": "OUT_OF_SCOPE",
            "difficulty": "hard",
            "evidence_mode": "none",
            "gold_chunk_ids": [],
            "acceptable_chunk_ids": [],
        },
    ]
    rankings = {
        "q_0001": ["c1", "c9"],  # R@1=1.0, MRR@10=1.0, nDCG@10=1.0
        "q_0002": ["c9", "c2", "c8"],  # R@1=0.0, R@5=0.5, MRR@10=0.5
    }
    res = evaluate_retrieval(eval_items, rankings, ks=(1, 5), mrr_k=10, ndcg_k=10)
    assert res["counts"]["total_items"] == 3
    assert res["counts"]["evaluated_answerable"] == 2
    assert res["counts"]["skipped_unanswerable"] == 1
    assert res["summary"]["recall@1"] == pytest.approx(0.5)
    assert res["summary"]["recall@5"] == pytest.approx(0.75)
    assert res["summary"]["mrr@10"] == pytest.approx(0.75)
    assert res["per_query"]["q_0001"]["first_relevant_rank"] == 1
    assert res["per_query"]["q_0002"]["first_relevant_rank"] == 2
    assert set(res["breakdowns"]["question_type"].keys()) == {"factual", "multi_clause"}


def test_validation_errors():
    with pytest.raises(ValueError):
        recall_at_k(["c1"], ["c1"], k=0)
    with pytest.raises(ValueError):
        mrr_at_k(["c1"], [], k=5)
    with pytest.raises(ValueError):
        recall_at_k(["c1"], ["c1"], k=1, evidence_mode="none")
