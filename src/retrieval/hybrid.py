"""Hybrid Retrieval combining Lexical BM25 and Dense Bi-Encoder via Reciprocal Rank Fusion (RRF).

RRF formula (Cormack et al., SIGIR 2009):
    score(d) = sum_{r in retrievers} w_r / (k + rank_r(d))

Key design safeguards:
  1. Zero-score lexical filtering (``drop_zero_score_lexical=True``): BM25 chunks
     with ``score <= 0.0`` have zero lexical overlap and are arbitrary corpus-order
     ties; they are excluded from contributing spurious RRF votes (critical for
     cross-script Romanized and English queries).
  2. Full score/rank provenance (``HybridRetrievedChunk``): preserves individual
     ``bm25_rank``, ``bm25_score``, ``dense_rank``, ``dense_score`` alongside the
     fused ``rrf_score`` for ablation analysis and API debug mode.
  3. Deterministic tie-breaking: ties in RRF score break by dense score, then BM25
     score, then ``chunk_id``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.retrieval.bm25 import BM25Retriever, RetrievedChunk
from src.retrieval.dense import DenseRetriever

DEVANAGARI_LETTER_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")


def has_devanagari_script(text: str) -> bool:
    """Return True if the query contains Devanagari script characters."""
    return bool(DEVANAGARI_LETTER_RE.search(text))


@dataclass(frozen=True)
class HybridRetrievedChunk:
    """Single hybrid-fused retrieval result with per-retriever provenance."""

    chunk_id: str
    score: float
    rank: int
    doc_id: str
    source: str
    language: str
    page: int
    section: str
    text: str
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None


def reciprocal_rank_fusion(
    bm25_results: Sequence[RetrievedChunk],
    dense_results: Sequence[RetrievedChunk],
    *,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    drop_zero_score_lexical: bool = True,
    top_k: int = 10,
) -> list[HybridRetrievedChunk]:
    """Fuse BM25 and Dense ranked lists using weighted Reciprocal Rank Fusion.

    Args:
        bm25_results: Ranked BM25 candidates.
        dense_results: Ranked dense bi-encoder candidates.
        rrf_k: RRF smoothing constant (default 60 per Cormack et al., 2009).
        bm25_weight: Weight applied to BM25 reciprocal ranks (>= 0).
        dense_weight: Weight applied to dense reciprocal ranks (>= 0).
        drop_zero_score_lexical: If True, ignore BM25 results with score <= 0.0.
        top_k: Number of fused results to return.

    Returns:
        Top-k ``HybridRetrievedChunk`` objects ordered by descending RRF score.
    """
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k!r}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if bm25_weight < 0.0 or dense_weight < 0.0:
        raise ValueError("RRF weights must be non-negative.")
    if bm25_weight == 0.0 and dense_weight == 0.0:
        raise ValueError("At least one RRF weight must be > 0.")

    chunk_meta: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}
    bm25_info: dict[str, tuple[int, float]] = {}
    dense_info: dict[str, tuple[int, float]] = {}

    if bm25_weight > 0.0:
        effective_rank = 0
        for item in bm25_results:
            if drop_zero_score_lexical and item.score <= 0.0:
                continue
            if item.chunk_id in bm25_info:
                continue
            effective_rank += 1
            chunk_meta.setdefault(item.chunk_id, item)
            bm25_info[item.chunk_id] = (effective_rank, float(item.score))
            rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (
                bm25_weight / (rrf_k + effective_rank)
            )

    if dense_weight > 0.0:
        effective_rank = 0
        for item in dense_results:
            if item.chunk_id in dense_info:
                continue
            effective_rank += 1
            chunk_meta.setdefault(item.chunk_id, item)
            dense_info[item.chunk_id] = (effective_rank, float(item.score))
            rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (
                dense_weight / (rrf_k + effective_rank)
            )

    # Sort by (-rrf_score, -dense_score, -bm25_score, chunk_id) for deterministic order
    ordered_ids = sorted(
        rrf_scores.keys(),
        key=lambda cid: (
            -rrf_scores[cid],
            -(dense_info[cid][1] if cid in dense_info else float("-inf")),
            -(bm25_info[cid][1] if cid in bm25_info else float("-inf")),
            cid,
        ),
    )[:top_k]

    fused: list[HybridRetrievedChunk] = []
    for rank, cid in enumerate(ordered_ids, start=1):
        base = chunk_meta[cid]
        b_rank, b_score = bm25_info.get(cid, (None, None))
        d_rank, d_score = dense_info.get(cid, (None, None))
        fused.append(
            HybridRetrievedChunk(
                chunk_id=cid,
                score=float(rrf_scores[cid]),
                rank=rank,
                doc_id=base.doc_id,
                source=base.source,
                language=base.language,
                page=base.page,
                section=base.section,
                text=base.text,
                bm25_rank=b_rank,
                bm25_score=b_score,
                dense_rank=d_rank,
                dense_score=d_score,
            )
        )
    return fused


class HybridRRFRetriever:
    """Hybrid retriever fusing BM25Retriever and DenseRetriever via RRF."""

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        *,
        rrf_k: int = 60,
        candidate_k: int = 100,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        drop_zero_score_lexical: bool = True,
        script_aware: bool = False,
    ) -> None:
        if bm25.chunk_ids != dense.chunk_ids:
            raise ValueError(
                f"BM25 corpus ({len(bm25.chunk_ids)} chunks) and Dense corpus "
                f"({len(dense.chunk_ids)} chunks) are not aligned."
            )
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be >= 1, got {candidate_k!r}")

        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.drop_zero_score_lexical = drop_zero_score_lexical
        self.script_aware = script_aware

    @property
    def corpus_size(self) -> int:
        return self.bm25.corpus_size

    def _effective_bm25_weight(self, query: str) -> float:
        """Gate off lexical BM25 on non-Devanagari queries when script_aware=True."""
        if self.script_aware and not has_devanagari_script(query):
            return 0.0
        return self.bm25_weight

    def retrieve_with_dense_vector(
        self,
        query: str,
        dense_query_vec: np.ndarray,
        top_k: int = 10,
    ) -> list[HybridRetrievedChunk]:
        """Fuse live BM25 search with precomputed dense query vector search."""
        pool_k = max(self.candidate_k, top_k)
        eff_bm25_weight = self._effective_bm25_weight(query)
        bm25_hits = self.bm25.retrieve(query, top_k=pool_k) if eff_bm25_weight > 0.0 else []
        dense_hits = self.dense.retrieve_by_vector(dense_query_vec, top_k=pool_k)
        return reciprocal_rank_fusion(
            bm25_hits,
            dense_hits,
            rrf_k=self.rrf_k,
            bm25_weight=eff_bm25_weight,
            dense_weight=self.dense_weight,
            drop_zero_score_lexical=self.drop_zero_score_lexical,
            top_k=top_k,
        )

    def retrieve(self, query: str, top_k: int = 10) -> list[HybridRetrievedChunk]:
        """Fuse live BM25 and live Dense search (requires DenseRetriever with query_encoder)."""
        pool_k = max(self.candidate_k, top_k)
        eff_bm25_weight = self._effective_bm25_weight(query)
        bm25_hits = self.bm25.retrieve(query, top_k=pool_k) if eff_bm25_weight > 0.0 else []
        dense_hits = self.dense.retrieve(query, top_k=pool_k)
        return reciprocal_rank_fusion(
            bm25_hits,
            dense_hits,
            rrf_k=self.rrf_k,
            bm25_weight=eff_bm25_weight,
            dense_weight=self.dense_weight,
            drop_zero_score_lexical=self.drop_zero_score_lexical,
            top_k=top_k,
        )
