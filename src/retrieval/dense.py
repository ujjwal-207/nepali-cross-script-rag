"""Dense bi-encoder retriever (BGE-M3 & multilingual-e5-large) backed by FAISS.

Supports two complementary workflows:
  1. Precomputed artifact mode (zero PyTorch required locally): load L2-normalized
     embeddings / ``index.faiss`` computed on a Kaggle or Colab T4 GPU and run
     exact cosine-similarity search via ``faiss.IndexFlatIP`` in < 1 ms/query.
  2. Live encoder mode (when ``sentence-transformers`` is installed): encode
     chunks and queries directly with the model's exact required prefixes.

Key safeguards:
  - Explicit model registry enforcing ``"query: "`` / ``"passage: "`` prefixes
    for ``intfloat/multilingual-e5-large`` and no prefix for ``BAAI/bge-m3``.
  - Parallel-English exclusion: defaults to ``languages=("ne",)`` (excluding ``nrb_mp_2082_83_en``)
    and verifies strict 1:1 ``chunk_id`` order alignment when loading artifacts.
  - Zero metadata leakage: encodes strictly ``chunk["text"]`` (never English ``title``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.retrieval.bm25 import RetrievedChunk, load_corpus


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a multilingual dense bi-encoder model."""

    slug: str
    model_name: str
    query_prefix: str
    passage_prefix: str
    embedding_dim: int
    max_seq_length: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "bge-m3": ModelSpec(
        slug="bge-m3",
        model_name="BAAI/bge-m3",
        query_prefix="",
        passage_prefix="",
        embedding_dim=1024,
        max_seq_length=2048,
    ),
    "multilingual-e5-large": ModelSpec(
        slug="multilingual-e5-large",
        model_name="intfloat/multilingual-e5-large",
        query_prefix="query: ",
        passage_prefix="passage: ",
        embedding_dim=1024,
        max_seq_length=512,
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    """Resolve a model slug or full Hugging Face repo ID to a ModelSpec."""
    if model_key in MODEL_SPECS:
        return MODEL_SPECS[model_key]
    for spec in MODEL_SPECS.values():
        if spec.model_name == model_key:
            return spec
    known = ", ".join(sorted(MODEL_SPECS))
    raise KeyError(f"Unknown dense model {model_key!r}. Known specs: {known}")


def format_query(text: str, spec: ModelSpec) -> str:
    """Apply the model's required query prefix."""
    return f"{spec.query_prefix}{text}"


def format_passage(text: str, spec: ModelSpec) -> str:
    """Apply the model's required passage prefix."""
    return f"{spec.passage_prefix}{text}"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D array to contiguous float32 (safe for zero vectors)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        return np.ascontiguousarray(arr / safe_norms, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")


def build_faiss_ip_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build an exact cosine-similarity FAISS IndexFlatIP from L2-normalized vectors."""
    normed = l2_normalize(embeddings)
    if normed.ndim != 2 or normed.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {normed.shape}")
    index = faiss.IndexFlatIP(normed.shape[1])
    index.add(normed)
    return index


def save_dense_artifacts(
    output_dir: str | Path,
    *,
    chunk_ids: Sequence[str],
    chunk_embeddings: np.ndarray,
    model_spec: ModelSpec,
    languages: Sequence[str] | str = ("ne",),
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save chunk_ids, L2-normalized embeddings, FAISS index, and metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    normed = l2_normalize(chunk_embeddings)
    if len(chunk_ids) != normed.shape[0]:
        raise ValueError(
            f"chunk_ids length ({len(chunk_ids)}) != embeddings rows ({normed.shape[0]})"
        )

    index = build_faiss_ip_index(normed)
    faiss.write_index(index, str(out / "index.faiss"))
    np.save(out / "chunk_embeddings.npy", normed)
    (out / "chunk_ids.json").write_text(
        json.dumps(list(chunk_ids), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    meta: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "slug": model_spec.slug,
        "model_name": model_spec.model_name,
        "query_prefix": model_spec.query_prefix,
        "passage_prefix": model_spec.passage_prefix,
        "max_seq_length": model_spec.max_seq_length,
        "embedding_dim": int(normed.shape[1]),
        "corpus_size": int(normed.shape[0]),
        "languages": list(languages) if not isinstance(languages, str) else languages,
        "index_type": "IndexFlatIP",
        "l2_normalized": True,
    }
    if extra_metadata:
        meta.update(extra_metadata)

    (out / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def load_query_embeddings(npz_path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load precomputed query embeddings from a ``*_query_embeddings.npz`` file.

    Returns:
        Mapping ``script_name -> {qid -> float32 vector}`` for scripts present
        in the archive (``devanagari``, ``romanized``, ``english``).
    """
    path = Path(npz_path)
    data = np.load(path, allow_pickle=False)
    qids = [str(q) for q in data["qids"].tolist()]
    by_script: dict[str, dict[str, np.ndarray]] = {}
    for script in ("devanagari", "romanized", "english"):
        if script not in data.files:
            continue
        mat = l2_normalize(data[script])
        if mat.shape[0] != len(qids):
            raise ValueError(
                f"Script {script!r} has {mat.shape[0]} rows, expected {len(qids)} in {path}"
            )
        by_script[script] = {qid: mat[i] for i, qid in enumerate(qids)}
    return by_script


class DenseRetriever:
    """Exact cosine-similarity dense retriever backed by FAISS IndexFlatIP."""

    def __init__(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
        *,
        model_spec: ModelSpec | None = None,
        index: faiss.Index | None = None,
        query_encoder: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("DenseRetriever requires a non-empty sequence of chunks.")

        normed = l2_normalize(embeddings)
        if normed.ndim != 2 or normed.shape[0] != len(chunks):
            raise ValueError(
                f"Embeddings shape {normed.shape} does not match corpus size {len(chunks)}"
            )

        self.chunks: list[dict[str, Any]] = list(chunks)
        self.chunk_ids: list[str] = [c["chunk_id"] for c in self.chunks]
        self.embeddings: np.ndarray = normed
        self.embedding_dim: int = int(normed.shape[1])
        self.model_spec: ModelSpec | None = model_spec
        self._index: faiss.Index = index if index is not None else build_faiss_ip_index(normed)
        self._query_encoder = query_encoder

        if self._index.ntotal != len(self.chunks):
            raise ValueError(
                f"FAISS index ntotal ({self._index.ntotal}) != corpus size ({len(self.chunks)})"
            )

    @property
    def corpus_size(self) -> int:
        return len(self.chunks)

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: str | Path,
        chunks_path: str | Path,
        *,
        languages: Iterable[str] | None = ("ne",),
        query_encoder: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> DenseRetriever:
        """Load a DenseRetriever from precomputed GPU artifacts and verify alignment."""
        art = Path(artifact_dir)
        chunks = load_corpus(chunks_path, languages=languages)
        corpus_ids = [c["chunk_id"] for c in chunks]

        saved_ids = json.loads((art / "chunk_ids.json").read_text(encoding="utf-8"))
        if saved_ids != corpus_ids:
            raise ValueError(
                f"Artifact chunk_ids in {art / 'chunk_ids.json'} ({len(saved_ids)} items) "
                f"do not match loaded corpus ({len(corpus_ids)} items, languages={languages!r})."
            )

        embeddings = np.load(art / "chunk_embeddings.npy")
        faiss_path = art / "index.faiss"
        index = faiss.read_index(str(faiss_path)) if faiss_path.exists() else None

        spec: ModelSpec | None = None
        meta_path = art / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            slug = meta.get("slug") or meta.get("model_name")
            if slug in MODEL_SPECS:
                spec = MODEL_SPECS[slug]
            elif meta.get("model_name"):
                spec = ModelSpec(
                    slug=str(meta.get("slug", "custom")),
                    model_name=str(meta["model_name"]),
                    query_prefix=str(meta.get("query_prefix", "")),
                    passage_prefix=str(meta.get("passage_prefix", "")),
                    embedding_dim=int(meta.get("embedding_dim", embeddings.shape[1])),
                    max_seq_length=int(meta.get("max_seq_length", 512)),
                )

        return cls(
            chunks,
            embeddings,
            model_spec=spec,
            index=index,
            query_encoder=query_encoder,
        )

    @classmethod
    def from_model(
        cls,
        chunks_path: str | Path,
        model_key: str,
        *,
        languages: Iterable[str] | None = ("ne",),
        device: str | None = None,
        batch_size: int = 32,
    ) -> DenseRetriever:
        """Encode chunks live using sentence-transformers (requires torch + sentence-transformers)."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Either install it or load "
                "precomputed GPU artifacts via DenseRetriever.from_artifacts(...)."
            ) from exc

        spec = get_model_spec(model_key)
        chunks = load_corpus(chunks_path, languages=languages)
        model = SentenceTransformer(spec.model_name, device=device)
        model.max_seq_length = spec.max_seq_length

        passages = [format_passage(c["text"], spec) for c in chunks]
        embeddings = model.encode(
            passages,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        def _encode_queries(queries: Sequence[str]) -> np.ndarray:
            formatted = [format_query(q, spec) for q in queries]
            return model.encode(
                formatted,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        return cls(chunks, embeddings, model_spec=spec, query_encoder=_encode_queries)

    def score_all_by_vector(self, query_vec: np.ndarray) -> np.ndarray:
        """Compute exact cosine similarity scores against all corpus chunks."""
        q = l2_normalize(query_vec)
        if q.ndim != 1 or q.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Expected 1D query vector of dim {self.embedding_dim}, got shape {q.shape}"
            )
        return np.asarray(self.embeddings @ q, dtype=np.float64)

    def retrieve_by_vector(self, query_vec: np.ndarray, top_k: int = 10) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using FAISS IndexFlatIP for a precomputed query vector."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        q = l2_normalize(query_vec)
        if q.ndim != 1 or q.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Expected 1D query vector of dim {self.embedding_dim}, got shape {q.shape}"
            )

        k = min(top_k, len(self.chunks))
        scores, indices = self._index.search(q.reshape(1, -1), k)

        results: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(
            zip(indices[0].tolist(), scores[0].tolist(), strict=True), start=1
        ):
            if idx < 0:
                continue
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    score=float(score),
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

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Encode raw text queries using the attached live encoder."""
        if self._query_encoder is None:
            raise RuntimeError(
                "No live query_encoder attached. Use retrieve_by_vector() with "
                "precomputed query embeddings, or construct via DenseRetriever.from_model()."
            )
        return l2_normalize(self._query_encoder(queries))

    def score_all(self, query: str) -> np.ndarray:
        """Encode a single query and score all chunks."""
        vec = self.encode_queries([query])[0]
        return self.score_all_by_vector(vec)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Encode a single query and retrieve top_k chunks."""
        vec = self.encode_queries([query])[0]
        return self.retrieve_by_vector(vec, top_k=top_k)
