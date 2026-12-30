"""Unit tests for src.retrieval.dense (model prefixes, FAISS cosine search, artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.retrieval.dense import (
    DenseRetriever,
    format_passage,
    format_query,
    get_model_spec,
    l2_normalize,
    load_query_embeddings,
    save_dense_artifacts,
)


def _sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "doc1_c001",
            "doc_id": "doc1",
            "source": "NRB",
            "language": "ne",
            "page": 1,
            "section": "मार्जिन",
            "text": "शेयर धितो कर्जा ७० प्रतिशत सीमा।",
        },
        {
            "chunk_id": "doc2_c001",
            "doc_id": "doc2",
            "source": "NEPSE",
            "language": "ne",
            "page": 2,
            "section": "सूचीकरण",
            "text": "धितोपत्र सूचीकरण विनियमावली २०७५।",
        },
        {
            "chunk_id": "doc3_c001",
            "doc_id": "doc3",
            "source": "SEBON",
            "language": "ne",
            "page": 3,
            "section": "निष्कासन",
            "text": "प्राथमिक निष्कासन तथा बिक्री प्रबन्धक।",
        },
    ]


def test_model_spec_prefixes_for_bge_m3_and_me5():
    e5 = get_model_spec("multilingual-e5-large")
    assert e5.model_name == "intfloat/multilingual-e5-large"
    assert format_query("margin lending limit?", e5) == "query: margin lending limit?"
    assert format_passage("नेपाल राष्ट्र बैंक", e5) == "passage: नेपाल राष्ट्र बैंक"
    assert e5.max_seq_length == 512

    bge = get_model_spec("BAAI/bge-m3")
    assert bge.slug == "bge-m3"
    assert format_query("margin lending limit?", bge) == "margin lending limit?"
    assert format_passage("नेपाल राष्ट्र बैंक", bge) == "नेपाल राष्ट्र बैंक"
    assert bge.max_seq_length == 2048


def test_l2_normalize_handles_1d_2d_and_zero_vector():
    v = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(v, [0.6, 0.8])
    assert np.linalg.norm(v) == pytest.approx(1.0)

    m = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(m[0], [0.6, 0.8])
    assert np.allclose(m[1], [0.0, 0.0])


def test_dense_retriever_exact_cosine_ranking_and_artifact_roundtrip(tmp_path: Path):
    chunks = _sample_chunks()
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
        encoding="utf-8",
    )

    # Orthogonal basis embeddings so cosine similarity is unambiguous
    raw_embs = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
        ],
        dtype=np.float32,
    )
    art_dir = tmp_path / "artifacts" / "bge-m3"
    save_dense_artifacts(
        art_dir,
        chunk_ids=[c["chunk_id"] for c in chunks],
        chunk_embeddings=raw_embs,
        model_spec=get_model_spec("bge-m3"),
    )

    retriever = DenseRetriever.from_artifacts(art_dir, chunks_path, languages=("ne",))
    assert retriever.corpus_size == 3
    assert retriever.embedding_dim == 4

    qvec = np.array([0.1, 0.99, 0.0, 0.0], dtype=np.float32)
    hits = retriever.retrieve_by_vector(qvec, top_k=3)
    assert [h.chunk_id for h in hits] == ["doc2_c001", "doc1_c001", "doc3_c001"]
    assert hits[0].score > hits[1].score > hits[2].score

    all_scores = retriever.score_all_by_vector(qvec)
    assert all_scores.shape == (3,)
    assert all_scores[1] == pytest.approx(hits[0].score, abs=1e-5)


def test_from_artifacts_rejects_chunk_id_mismatch(tmp_path: Path):
    chunks = _sample_chunks()
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
        encoding="utf-8",
    )

    art_dir = tmp_path / "bad_art"
    save_dense_artifacts(
        art_dir,
        chunk_ids=["doc1_c001", "doc3_c001", "doc2_c001"],  # wrong order
        chunk_embeddings=np.eye(3, dtype=np.float32),
        model_spec=get_model_spec("bge-m3"),
    )

    with pytest.raises(ValueError, match="do not match loaded corpus"):
        DenseRetriever.from_artifacts(art_dir, chunks_path, languages=("ne",))


def test_load_query_embeddings_npz(tmp_path: Path):
    npz_path = tmp_path / "dev_query_embeddings.npz"
    np.savez(
        npz_path,
        qids=np.array(["q_0001", "q_0002"]),
        devanagari=np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32),
        romanized=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        english=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )
    loaded = load_query_embeddings(npz_path)
    assert set(loaded.keys()) == {"devanagari", "romanized", "english"}
    assert np.allclose(loaded["devanagari"]["q_0001"], [0.6, 0.8])
    assert np.allclose(loaded["english"]["q_0002"], [1.0, 0.0])
