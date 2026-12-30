"""Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3) for two-stage retrieval.

Reranks top-N first-stage candidates (e.g., top-25 from Hybrid RRF) by scoring
each ``(query, chunk_text)`` pair jointly with full cross-attention.

Supports two modes:
  1. Live inference via ``CrossEncoderReranker.from_model(...)`` (requires
     ``sentence-transformers`` + PyTorch, ideally on GPU).
  2. Precomputed / injectable scorer mode (zero PyTorch required locally) so
     Kaggle/Colab GPU reranker scores can be evaluated identically through
     ``src/evaluation/retrieval_metrics.py`` and unit-tested deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.retrieval.bm25 import RetrievedChunk
from src.retrieval.hybrid import HybridRetrievedChunk

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH = 1024

CandidateChunk = RetrievedChunk | HybridRetrievedChunk


@dataclass(frozen=True)
class RerankedChunk:
    """Single cross-encoder reranked result with full pipeline provenance."""

    chunk_id: str
    score: float
    prob: float
    rank: int
    initial_rank: int
    initial_score: float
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


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapping raw cross-encoder logits to (0, 1)."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _extract_provenance(
    cand: CandidateChunk,
) -> tuple[int | None, float | None, int | None, float | None]:
    if isinstance(cand, HybridRetrievedChunk):
        return cand.bm25_rank, cand.bm25_score, cand.dense_rank, cand.dense_score
    return None, None, None, None


class CrossEncoderReranker:
    """Multilingual cross-encoder reranker (default: BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        scorer: Callable[[Sequence[tuple[str, str]]], Sequence[float]],
        *,
        model_name: str = DEFAULT_RERANKER_MODEL,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self._scorer = scorer
        self.model_name = model_name
        self.max_length = max_length

    @classmethod
    def from_model(
        cls,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
        use_fp16: bool = True,
        batch_size: int = 32,
    ) -> CrossEncoderReranker:
        """Load a Hugging Face CrossEncoder model via sentence-transformers."""
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers and torch are required for live reranking. "
                "For local CPU evaluation, use precomputed GPU scores from "
                "notebooks/02_cross_encoder_rerank.ipynb."
            ) from exc

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_kwargs: dict[str, Any] = {}
        if use_fp16 and resolved_device.startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16

        model = CrossEncoder(
            model_name,
            max_length=max_length,
            device=resolved_device,
            automodel_args=model_kwargs if model_kwargs else None,
        )

        def _score_pairs(pairs: Sequence[tuple[str, str]]) -> list[float]:
            if not pairs:
                return []
            raw = model.predict(
                list(pairs),
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return [float(x) for x in raw.tolist()]

        return cls(_score_pairs, model_name=model_name, max_length=max_length)

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return raw cross-encoder relevance logits for (query, text) pairs."""
        if not pairs:
            return []
        scores = [float(s) for s in self._scorer(pairs)]
        if len(scores) != len(pairs):
            raise ValueError(
                f"Scorer returned {len(scores)} scores for {len(pairs)} pairs."
            )
        return scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[CandidateChunk],
        *,
        top_k: int | None = 5,
    ) -> list[RerankedChunk]:
        """Rerank first-stage candidates for a single query.

        Args:
            query: User query text in any script (Devanagari, Romanized, English).
            candidates: First-stage ranked candidates (e.g., top-25 from Hybrid RRF).
            top_k: Number of reranked results to return (None returns all candidates sorted).
        """
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be >= 1 or None, got {top_k!r}")
        if not candidates:
            return []

        pairs = [(query, cand.text) for cand in candidates]
        scores = self.score_pairs(pairs)
        scores_by_id = {
            cand.chunk_id: score
            for cand, score in zip(candidates, scores, strict=True)
        }
        return rerank_from_scores(candidates, scores_by_id, top_k=top_k)


def rerank_from_scores(
    candidates: Sequence[CandidateChunk],
    scores_by_chunk_id: Mapping[str, float],
    *,
    top_k: int | None = 5,
) -> list[RerankedChunk]:
    """Sort candidates by precomputed cross-encoder scores with deterministic tie-breaking.

    Ties break by ``(-rerank_score, initial_rank, chunk_id)``.
    """
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 or None, got {top_k!r}")
    if not candidates:
        return []

    scored_items: list[tuple[CandidateChunk, float]] = []
    seen: set[str] = set()
    for cand in candidates:
        if cand.chunk_id in seen:
            continue
        seen.add(cand.chunk_id)
        if cand.chunk_id not in scores_by_chunk_id:
            raise KeyError(
                f"Missing cross-encoder score for candidate chunk_id={cand.chunk_id!r}"
            )
        scored_items.append((cand, float(scores_by_chunk_id[cand.chunk_id])))

    scored_items.sort(
        key=lambda pair: (-pair[1], pair[0].rank, pair[0].chunk_id)
    )
    if top_k is not None:
        scored_items = scored_items[:top_k]

    reranked: list[RerankedChunk] = []
    for new_rank, (cand, logit) in enumerate(scored_items, start=1):
        b_rank, b_score, d_rank, d_score = _extract_provenance(cand)
        reranked.append(
            RerankedChunk(
                chunk_id=cand.chunk_id,
                score=logit,
                prob=sigmoid(logit),
                rank=new_rank,
                initial_rank=cand.rank,
                initial_score=float(cand.score),
                doc_id=cand.doc_id,
                source=cand.source,
                language=cand.language,
                page=cand.page,
                section=cand.section,
                text=cand.text,
                bm25_rank=b_rank,
                bm25_score=b_score,
                dense_rank=d_rank,
                dense_score=d_score,
            )
        )
    return reranked
