"""Unit tests for src.retrieval.hybrid (Reciprocal Rank Fusion)."""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval.bm25 import BM25Retriever, RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import (
    HybridRRFRetriever,
    has_devanagari_script,
    reciprocal_rank_fusion,
)


def _rc(cid: str, score: float, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        score=score,
        rank=rank,
        doc_id="doc1",
        source="NRB",
        language="ne",
        page=1,
        section="sec",
        text=f"text for {cid}",
    )


def test_rrf_hand_worked_scores_and_provenance():
    # c2 appears at rank 2 in BM25 and rank 1 in Dense -> highest combined RRF
    # c1 appears at rank 1 in BM25 and rank 3 in Dense
    # c3 appears only in Dense at rank 2
    bm25 = [_rc("c1", 10.0, 1), _rc("c2", 8.0, 2)]
    dense = [_rc("c2", 0.9, 1), _rc("c3", 0.8, 2), _rc("c1", 0.7, 3)]

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60, top_k=3)
    assert [h.chunk_id for h in fused] == ["c2", "c1", "c3"]

    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[0].bm25_rank == 2
    assert fused[0].bm25_score == pytest.approx(8.0)
    assert fused[0].dense_rank == 1
    assert fused[0].dense_score == pytest.approx(0.9)

    assert fused[1].score == pytest.approx(1.0 / 61 + 1.0 / 63)
    assert fused[2].score == pytest.approx(1.0 / 62)
    assert fused[2].bm25_rank is None
    assert fused[2].dense_rank == 2


def test_rrf_drops_zero_score_lexical_ties_by_default():
    # Simulate an English query where BM25 has zero lexical overlap (all 0.0 ties)
    bm25 = [_rc("c_irrelevant", 0.0, 1), _rc("c_other", 0.0, 2)]
    dense = [_rc("c_gold", 0.85, 1), _rc("c_irrelevant", 0.30, 2)]

    fused = reciprocal_rank_fusion(
        bm25, dense, rrf_k=60, drop_zero_score_lexical=True, top_k=2
    )
    assert fused[0].chunk_id == "c_gold"
    assert fused[0].score == pytest.approx(1.0 / 61)
    assert fused[1].chunk_id == "c_irrelevant"
    assert fused[1].bm25_rank is None  # zero-score BM25 tie was ignored


def test_rrf_weights_and_validation():
    bm25 = [_rc("c_lex", 12.0, 1)]
    dense = [_rc("c_sem", 0.9, 1)]

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60, bm25_weight=0.5, dense_weight=1.5, top_k=2)
    assert [h.chunk_id for h in fused] == ["c_sem", "c_lex"]
    assert fused[0].score == pytest.approx(1.5 / 61)
    assert fused[1].score == pytest.approx(0.5 / 61)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(bm25, dense, rrf_k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(bm25, dense, bm25_weight=0.0, dense_weight=0.0)


def test_hybrid_retriever_rejects_misaligned_corpora():
    c1 = [
        {"chunk_id": "a_c001", "doc_id": "a", "source": "NRB", "language": "ne", "page": 1, "section": "s", "text": "नेपाल बैंक"},
        {"chunk_id": "b_c001", "doc_id": "b", "source": "NRB", "language": "ne", "page": 1, "section": "s", "text": "शेयर बजार"},
    ]
    c2 = list(reversed(c1))
    bm25 = BM25Retriever(c1)
    dense = DenseRetriever(c2, np.eye(2, dtype=np.float32))

    with pytest.raises(ValueError, match="not aligned"):
        HybridRRFRetriever(bm25, dense)


def test_script_aware_hybrid_gates_bm25_on_latin_queries():
    assert has_devanagari_script("नेपाल राष्ट्र बैंक २०८२") is True
    assert has_devanagari_script("NRB monetary policy 2082/83") is False
    assert has_devanagari_script("share dhito karja ko limit kati ho?") is False

    chunks = [
        {
            "chunk_id": "a_c001",
            "doc_id": "a",
            "source": "NRB",
            "language": "ne",
            "page": 1,
            "section": "s",
            "text": "आर्थिक वर्ष २०८२/८३ को सामान्य विवरण।",
        },
        {
            "chunk_id": "b_c001",
            "doc_id": "b",
            "source": "NRB",
            "language": "ne",
            "page": 2,
            "section": "s",
            "text": "शेयर धितो मार्जिन कर्जा सीमा ७० प्रतिशत।",
        },
    ]
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, np.eye(2, dtype=np.float32))
    hyb = HybridRRFRetriever(bm25, dense, script_aware=True)

    # English query contains "2082" (spurious BM25 match on a_c001),
    # while dense vector strongly prefers b_c001. Script-aware gating ignores BM25.
    hits = hyb.retrieve_with_dense_vector(
        "What is the margin lending limit in 2082?",
        np.array([0.0, 1.0], dtype=np.float32),
        top_k=2,
    )
    assert hits[0].chunk_id == "b_c001"
    assert hits[0].bm25_rank is None
    assert hits[0].dense_rank == 1
