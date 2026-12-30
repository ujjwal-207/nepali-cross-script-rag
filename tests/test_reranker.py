"""Unit tests for src.retrieval.reranker (cross-encoder reranking & provenance)."""

from __future__ import annotations

import pytest

from src.retrieval.hybrid import HybridRetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker, rerank_from_scores, sigmoid


def _hc(cid: str, rank: int, score: float, bm25_rank: int | None = None, dense_rank: int | None = None) -> HybridRetrievedChunk:
    return HybridRetrievedChunk(
        chunk_id=cid,
        score=score,
        rank=rank,
        doc_id="doc1",
        source="NRB",
        language="ne",
        page=1,
        section="sec",
        text=f"chunk text {cid}",
        bm25_rank=bm25_rank,
        bm25_score=10.0 if bm25_rank else None,
        dense_rank=dense_rank,
        dense_score=0.8 if dense_rank else None,
    )


def test_sigmoid_numeric_stability():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)


def test_cross_encoder_reranker_reorders_and_preserves_provenance():
    candidates = [
        _hc("c1", rank=1, score=0.032, bm25_rank=1, dense_rank=2),
        _hc("c2", rank=2, score=0.031, bm25_rank=3, dense_rank=1),
        _hc("c3", rank=3, score=0.015, bm25_rank=None, dense_rank=5),
    ]

    # Mock scorer gives c3 the highest logit, c1 lowest
    score_map = {"chunk text c1": -1.5, "chunk text c2": 0.5, "chunk text c3": 3.2}
    reranker = CrossEncoderReranker(lambda pairs: [score_map[p[1]] for p in pairs])

    top2 = reranker.rerank("margin lending limit?", candidates, top_k=2)
    assert [r.chunk_id for r in top2] == ["c3", "c2"]
    assert top2[0].rank == 1
    assert top2[0].initial_rank == 3
    assert top2[0].score == pytest.approx(3.2)
    assert top2[0].prob == pytest.approx(sigmoid(3.2))
    assert top2[0].dense_rank == 5
    assert top2[0].bm25_rank is None

    assert top2[1].rank == 2
    assert top2[1].initial_rank == 2
    assert top2[1].bm25_rank == 3


def test_rerank_from_scores_deterministic_tie_breaking_and_errors():
    candidates = [
        _hc("c_b", rank=1, score=0.03),
        _hc("c_a", rank=2, score=0.02),
    ]
    # Exact tie in reranker logit -> breaks by initial_rank (c_b was rank 1)
    res = rerank_from_scores(candidates, {"c_b": 1.0, "c_a": 1.0}, top_k=2)
    assert [r.chunk_id for r in res] == ["c_b", "c_a"]

    with pytest.raises(KeyError, match="Missing cross-encoder score"):
        rerank_from_scores(candidates, {"c_b": 1.0}, top_k=2)

    with pytest.raises(ValueError, match="top_k"):
        rerank_from_scores(candidates, {"c_b": 1.0, "c_a": 1.0}, top_k=0)
