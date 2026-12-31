"""Unit tests for src.retrieval.bm25 (Devanagari tokenization, Nepali-only filtering, ranking)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.retrieval.bm25 import BM25Retriever, load_corpus, tokenize


def test_tokenize_preserves_devanagari_matras_and_conjuncts():
    text = "नेपाल राष्ट्र बैंकको मौद्रिक नीति २०८२/८३ (CD ratio ९०%) ।"
    tokens = tokenize(text, normalize_digits=True)
    # Matras and conjuncts must stay intact (never split like Python re \w+)
    assert "नेपाल" in tokens
    assert "राष्ट्र" in tokens
    assert "बैंकको" in tokens
    assert "मौद्रिक" in tokens
    assert "नीति" in tokens
    # Devanagari digits normalized to ASCII
    assert "2082" in tokens
    assert "83" in tokens
    assert "90" in tokens
    # Latin lowercased, danda stripped
    assert "cd" in tokens
    assert "ratio" in tokens
    assert "।" not in tokens


def test_tokenize_without_digit_normalization():
    tokens = tokenize("दफा २२ (2082)", normalize_digits=False)
    assert "२२" in tokens
    assert "2082" in tokens


def test_load_corpus_excludes_english_by_default(tmp_path: Path):
    chunks_file = tmp_path / "chunks.jsonl"
    rows = [
        {
            "chunk_id": "nrb_mp_2082_83_ne_c001",
            "doc_id": "nrb_mp_2082_83_ne",
            "source": "NRB",
            "language": "ne",
            "page": 1,
            "section": "पृष्ठभूमि",
            "text": "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीति",
        },
        {
            "chunk_id": "nrb_mp_2082_83_en_c001",
            "doc_id": "nrb_mp_2082_83_en",
            "source": "NRB",
            "language": "en",
            "page": 1,
            "section": "Background",
            "text": "Monetary Policy for FY 2082/83",
        },
    ]
    chunks_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    ne_only = load_corpus(chunks_file)
    assert [c["chunk_id"] for c in ne_only] == ["nrb_mp_2082_83_ne_c001"]

    all_chunks = load_corpus(chunks_file, languages=None)
    assert len(all_chunks) == 2


def test_bm25_ranks_matching_nepali_chunk_first_and_ignores_english_title():
    chunks = [
        {
            "chunk_id": "doc1_c001",
            "doc_id": "doc1",
            "title": "Margin Lending Directive English Title",
            "source": "NRB",
            "language": "ne",
            "page": 1,
            "section": "मार्जिन",
            "text": "शेयर धितो राखी मार्जिन प्रकृतिको कर्जा प्रवाह गर्दा अधिकतम ७० प्रतिशत सीमा कायम हुनेछ।",
        },
        {
            "chunk_id": "doc2_c001",
            "doc_id": "doc2",
            "title": "Securities Listing Bylaws",
            "source": "NEPSE",
            "language": "ne",
            "page": 1,
            "section": "सूचीकरण",
            "text": "धितोपत्र सूचीकरण विनियमावली २०७५ अनुसार कम्पनीले वार्षिक शुल्क बुझाउनु पर्नेछ।",
        },
        {
            "chunk_id": "doc3_c001",
            "doc_id": "doc3",
            "title": "Monetary Policy Interest Corridor",
            "source": "NRB",
            "language": "ne",
            "page": 2,
            "section": "ब्याजदर",
            "text": "बैंकदर ६.० प्रतिशत र नीतिगत दर ४.५ प्रतिशत कायम गरिएको छ।",
        },
    ]
    retriever = BM25Retriever(chunks)

    # Devanagari query should rank doc1_c001 #1
    ne_results = retriever.retrieve("शेयर धितो मार्जिन कर्जा कति प्रतिशत?", top_k=3)
    assert ne_results[0].chunk_id == "doc1_c001"
    assert ne_results[0].score > 0.0

    # Pure English query matching ONLY English metadata title must have zero overlap
    en_results = retriever.retrieve("Margin Lending Directive English Title", top_k=3)
    assert all(r.score == 0.0 for r in en_results)


def test_bm25_on_real_corpus_excludes_en_doc():
    chunks_path = Path("data/processed/chunks.jsonl")
    if not chunks_path.exists():
        pytest.skip("Processed corpus not present")
    retriever = BM25Retriever.from_jsonl(chunks_path)
    assert retriever.corpus_size == 1336
    assert all(c["language"] == "ne" for c in retriever.chunks)
    assert all(c["doc_id"] != "nrb_mp_2082_83_en" for c in retriever.chunks)
