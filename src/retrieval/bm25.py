"""Lexical BM25 retriever for Nepali Financial Cross-Script RAG.

Key design decisions grounded in empirical corpus inspection:
  1. Devanagari-aware tokenization: Python's standard ``\\w+`` splits Devanagari
     words at vowel matras (``\\u093E-\\u094D``) and combining marks. We explicitly
     keep Devanagari letters, matras, nukta, halanta, and ZWJ/ZWNJ together while
     stripping danda (``।``, ``॥``) and punctuation.
  2. Parallel-English Exclusion: ``load_corpus`` defaults to
     ``languages=("ne",)``, excluding the parallel English document
     (``nrb_mp_2082_83_en``) from the primary cross-script index.
  3. Zero Metadata Leakage: Indexes strictly ``chunk["text"]`` (never the English
     ``title`` field in ``chunks.jsonl``) so English queries cannot spuriously
     match document-title metadata.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

# Devanagari digits U+0966..U+096F -> ASCII digits 0..9
DEVANAGARI_DIGITS_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")

# Devanagari block excluding danda (U+0964) and double danda (U+0965),
# preserving matras, nukta, halanta, anusvara, chandrabindu, and ZWJ/ZWNJ;
# plus ASCII alphanumeric tokens.
TOKEN_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F\u200C\u200D]+|[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    """Single ranked retrieval result."""

    chunk_id: str
    score: float
    rank: int
    doc_id: str
    source: str
    language: str
    page: int
    section: str
    text: str


def tokenize(text: str, *, normalize_digits: bool = True) -> list[str]:
    """Tokenize Devanagari + Latin text without shredding Devanagari matras.

    Args:
        text: Input string in Devanagari, Romanized Nepali, English, or code-mixed.
        normalize_digits: If True, map Devanagari digits (०-९) to ASCII (0-9).

    Returns:
        List of normalized tokens.
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFC", text)
    if normalize_digits:
        normalized = normalized.translate(DEVANAGARI_DIGITS_TRANS)
    normalized = normalized.lower()
    return TOKEN_RE.findall(normalized)


def load_corpus(
    chunks_path: str | Path,
    *,
    languages: Iterable[str] | None = ("ne",),
) -> list[dict[str, Any]]:
    """Load corpus chunks from JSONL with optional language filtering.

    Defaults to ``languages=("ne",)`` to prevent parallel English document
    leakage (``nrb_mp_2082_83_en``) in the primary cross-script retrieval benchmark.
    Pass ``languages=None`` to load all languages (e.g., for parallel-corpus ablation).
    """
    path = Path(chunks_path)
    allowed_langs = set(languages) if languages is not None else None
    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            cid = chunk["chunk_id"]
            if cid in seen_ids:
                raise ValueError(f"Duplicate chunk_id {cid!r} in {path} at line {line_no}")
            seen_ids.add(cid)

            if allowed_langs is not None and chunk.get("language") not in allowed_langs:
                continue
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"No chunks loaded from {path} with languages={languages!r}")
    return chunks


class BM25Retriever:
    """Okapi BM25 lexical retriever over corpus chunks."""

    def __init__(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        normalize_digits: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("BM25Retriever requires a non-empty sequence of chunks.")

        self.chunks: list[dict[str, Any]] = list(chunks)
        self.chunk_ids: list[str] = [c["chunk_id"] for c in self.chunks]
        self.k1 = k1
        self.b = b
        self.normalize_digits = normalize_digits

        # Index strictly chunk["text"] (never English metadata title)
        self._tokenized_corpus: list[list[str]] = [
            tokenize(c["text"], normalize_digits=self.normalize_digits)
            for c in self.chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)

    @classmethod
    def from_jsonl(
        cls,
        chunks_path: str | Path,
        *,
        languages: Iterable[str] | None = ("ne",),
        k1: float = 1.5,
        b: float = 0.75,
        normalize_digits: bool = True,
    ) -> BM25Retriever:
        """Build a BM25Retriever directly from a chunks.jsonl file."""
        chunks = load_corpus(chunks_path, languages=languages)
        return cls(chunks, k1=k1, b=b, normalize_digits=normalize_digits)

    @property
    def corpus_size(self) -> int:
        return len(self.chunks)

    @property
    def vocab_size(self) -> int:
        return len(self._bm25.idf)

    def score_all(self, query: str) -> np.ndarray:
        """Return BM25 scores for every chunk in corpus order."""
        tokens = tokenize(query, normalize_digits=self.normalize_digits)
        if not tokens:
            return np.zeros(len(self.chunks), dtype=np.float64)
        return np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Retrieve top_k chunks for a single query with deterministic tie-breaking."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")

        scores = self.score_all(query)
        k = min(top_k, len(self.chunks))
        # Stable sort by descending score (preserves corpus order on ties)
        top_indices = np.argsort(-scores, kind="mergesort")[:k]

        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(top_indices, start=1):
            c = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    score=float(scores[int(idx)]),
                    rank=rank,
                    doc_id=c.get("doc_id", ""),
                    source=c.get("source", ""),
                    language=c.get("language", ""),
                    page=int(c.get("page", 0)),
                    section=c.get("section", ""),
                    text=c["text"],
                )
            )
        return results

    def retrieve_batch(
        self,
        queries: Sequence[str],
        top_k: int = 10,
    ) -> list[list[RetrievedChunk]]:
        """Retrieve top_k chunks for a batch of queries."""
        return [self.retrieve(q, top_k=top_k) for q in queries]
