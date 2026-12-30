"""Offline deterministic tests for the FastAPI Cross-Script RAG backend."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.engine import RAGServiceEngine
from api.main import create_app
from src.generation.rag_pipeline import GroundedRAGPipeline
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever, MODEL_SPECS
from src.retrieval.query_normalizer import GroqQueryNormalizer
from src.retrieval.reranker import CrossEncoderReranker

SAMPLE_CHUNKS: list[dict[str, Any]] = [
    {
        "chunk_id": "nrb_mp_2082_83_ne_c010",
        "doc_id": "nrb_mp_2082_83_ne",
        "title": "NRB Monetary Policy 2082/83",
        "source": "NRB",
        "language": "ne",
        "page": 12,
        "section": "बुँदा ६२",
        "text": "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा नीतिगत दर ४.५ प्रतिशत र बैंकदर ६.० प्रतिशत तोकिएको छ।",
    },
    {
        "chunk_id": "nrb_ud_margin_ne_c004",
        "doc_id": "nrb_ud_margin_ne",
        "title": "NRB Unified Directive Margin Lending",
        "source": "NRB",
        "language": "ne",
        "page": 45,
        "section": "निर्देशन ३",
        "text": "शेयर धितो कर्जाको व्यक्तिगत सीमा रु. १५ करोड र संस्थागत सीमा रु. २० करोड तोकिएको छ।",
    },
    {
        "chunk_id": "sebon_ipo_ne_c007",
        "doc_id": "sebon_ipo_ne",
        "title": "SEBON Securities Registration and Issue Regulation",
        "source": "SEBON",
        "language": "ne",
        "page": 19,
        "section": "नियम ३०",
        "text": "सार्वजनिक निष्कासन (आईपीओ) मा धितोपत्र बाँडफाँड १० कार्य दिनभित्र गरिसक्नुपर्छ।",
    },
    {
        "chunk_id": "nepse_noise_ascii_c099",
        "doc_id": "nepse_misc_ne",
        "title": "NEPSE Circular",
        "source": "NEPSE",
        "language": "ne",
        "page": 2,
        "section": "परिपत्र",
        "text": "यो सूचना limit र individual र margin जस्ता अंग्रेजी शब्दहरू भएको सामान्य परिपत्र हो।",
    },
]


def _fake_embeddings() -> np.ndarray:
    # 4 orthogonal unit vectors in 4D so we can deterministically control dense ranks
    return np.eye(4, dtype=np.float32)


def _fake_query_encoder(queries: Sequence[str]) -> np.ndarray:
    vecs = []
    for q in queries:
        ql = q.lower()
        if "नीतिगत" in q or "policy rate" in ql or "bank rate" in ql:
            vecs.append([0.95, 0.2, 0.1, 0.05])
        elif "शेयर धितो" in q or "margin" in ql or "limit" in ql:
            vecs.append([0.1, 0.95, 0.1, 0.05])
        elif "आईपीओ" in q or "बाँडफाँड" in q or "ipo" in ql:
            vecs.append([0.1, 0.1, 0.95, 0.05])
        else:
            vecs.append([0.25, 0.25, 0.25, 0.25])
    return np.asarray(vecs, dtype=np.float32)


def _fake_rerank_scorer(pairs: Sequence[tuple[str, str]]) -> list[float]:
    scores = []
    for query, text in pairs:
        if ("शेयर धितो" in query or "margin" in query.lower()) and "१५ करोड" in text:
            scores.append(4.2)
        elif ("नीतिगत" in query or "policy" in query.lower()) and "४.५ प्रतिशत" in text:
            scores.append(3.8)
        elif ("आईपीओ" in query or "ipo" in query.lower()) and "१० कार्य दिन" in text:
            scores.append(3.5)
        else:
            scores.append(-1.5)
    return scores


def _make_normalizer(fail: bool = False) -> GroqQueryNormalizer:
    def _transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> tuple[int, Mapping[str, str], dict[str, Any]]:
        if fail:
            return 503, {}, {"error": {"message": "Groq unavailable"}}
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": "शेयर धितो कर्जाको व्यक्तिगत सीमा कति तोकिएको छ?"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 18,
                    "total_tokens": 58,
                },
            },
        )

    return GroqQueryNormalizer(
        api_key="test-groq-key",
        model="qwen/qwen3.8-27b",
        max_retries=0,
        fallback_on_error=False,
        transport=_transport,
        sleep_fn=lambda _: None,
    )


def _make_generator_factory(
    *,
    answer_payload: dict[str, Any] | None = None,
    stream_tokens: list[str] | None = None,
    stream_error_status: int | None = None,
):
    def _factory(provider: str, model: str | None) -> GroundedRAGPipeline:
        def _sync_transport(
            url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
        ) -> tuple[int, Mapping[str, str], dict[str, Any]]:
            body_obj = answer_payload or {
                "answer": (
                    "The individual margin lending limit is Rs. 15 crore "
                    "[nrb_ud_margin_ne_c004] (and fake [ghost_doc_c999])."
                ),
                "citations": ["nrb_ud_margin_ne_c004", "ghost_doc_c999"],
                "is_answerable": True,
                "confidence": "high",
            }
            content = json.dumps(body_obj, ensure_ascii=False)
            if provider == "gemini":
                return (
                    200,
                    {},
                    {
                        "candidates": [{"content": {"parts": [{"text": content}]}}],
                        "usageMetadata": {
                            "promptTokenCount": 120,
                            "candidatesTokenCount": 45,
                            "totalTokenCount": 165,
                        },
                    },
                )
            return (
                200,
                {},
                {
                    "choices": [{"message": {"content": content}}],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 45,
                        "total_tokens": 165,
                    },
                },
            )

        def _stream_transport(
            url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
        ) -> tuple[int, Mapping[str, str], Iterator[str]]:
            if stream_error_status is not None:
                return stream_error_status, {}, iter(['{"error": "upstream failed"}'])
            tokens = stream_tokens or [
                "The individual limit ",
                "is Rs. 15 crore ",
                "[nrb_ud_margin_ne_c004].",
            ]
            lines: list[str] = []
            if provider == "gemini":
                for i, tok in enumerate(tokens):
                    evt: dict[str, Any] = {
                        "candidates": [{"content": {"parts": [{"text": tok}]}}]
                    }
                    if i == len(tokens) - 1:
                        evt["usageMetadata"] = {
                            "promptTokenCount": 100,
                            "candidatesTokenCount": 25,
                            "totalTokenCount": 125,
                        }
                    lines.append(f"data: {json.dumps(evt, ensure_ascii=False)}")
            else:
                for tok in tokens:
                    evt = {"choices": [{"delta": {"content": tok}}]}
                    lines.append(f"data: {json.dumps(evt, ensure_ascii=False)}")
                lines.append(
                    "data: "
                    + json.dumps(
                        {
                            "choices": [{"delta": {}}],
                            "usage": {
                                "prompt_tokens": 90,
                                "completion_tokens": 20,
                                "total_tokens": 110,
                            },
                        }
                    )
                )
                lines.append("data: [DONE]")
            return 200, {}, iter(lines)

        return GroundedRAGPipeline(
            provider=provider,
            model=model,
            api_key="test-key",
            max_retries=0,
            transport=_sync_transport,
            stream_transport=_stream_transport,
            sleep_fn=lambda _: None,
        )

    return _factory


def _build_engine(
    *,
    with_dense: bool = True,
    with_reranker: bool = True,
    normalizer_fail: bool = False,
    answer_payload: dict[str, Any] | None = None,
    stream_tokens: list[str] | None = None,
    stream_error_status: int | None = None,
) -> RAGServiceEngine:
    bm25 = BM25Retriever(SAMPLE_CHUNKS)
    titles = {c["chunk_id"]: c["title"] for c in SAMPLE_CHUNKS}
    dense = (
        DenseRetriever(
            SAMPLE_CHUNKS,
            _fake_embeddings(),
            model_spec=MODEL_SPECS["bge-m3"],
            query_encoder=_fake_query_encoder,
        )
        if with_dense
        else None
    )
    reranker = (
        CrossEncoderReranker(_fake_rerank_scorer, model_name="BAAI/bge-reranker-v2-m3")
        if with_reranker
        else None
    )
    normalizer = _make_normalizer(fail=normalizer_fail)
    return RAGServiceEngine(
        bm25=bm25,
        title_by_chunk_id=titles,
        dense=dense,
        reranker=reranker,
        normalizer=normalizer,
        default_provider="gemini",
        default_model="gemini-3.5-flash-lite",
        generator_factory=_make_generator_factory(
            answer_payload=answer_payload,
            stream_tokens=stream_tokens,
            stream_error_status=stream_error_status,
        ),
    )


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_health_and_examples_endpoints() -> None:
    app = create_app(engine=_build_engine())
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["corpus_size"] == 4
        assert body["languages"] == ["ne"]
        assert body["retrieval_mode"] == "hybrid_rrf_rerank"
        assert body["dense_available"] is True
        assert body["dense_model"] == "BAAI/bge-m3"
        assert body["reranker_available"] is True
        assert body["default_provider"] == "gemini"
        assert body["default_model"] == "gemini-3.5-flash-lite"

        ex_resp = client.get("/examples")
        assert ex_resp.status_code == 200
        examples = ex_resp.json()["examples"]
        assert len(examples) >= 4
        assert any(e["is_unanswerable"] for e in examples)
        for item in examples:
            assert item["devanagari"] and item["romanized"] and item["english"]


def test_query_devanagari_full_glass_box_provenance() -> None:
    app = create_app(engine=_build_engine())
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={
                "query": "शेयर धितो कर्जाको व्यक्तिगत सीमा कति हो?",
                "top_k": 3,
                "rrf_mode": "script_aware",
                "use_reranker": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["detected_script"] == "devanagari"
        assert data["response_language"] == "nepali"
        assert data["provenance"]["was_normalized"] is False
        assert data["provenance"]["bm25_weight_applied"] == 1.0
        assert data["provenance"]["dense_weight_applied"] == 1.0
        assert data["provenance"]["reranker_applied"] is True
        assert data["provenance"]["retrieval_mode"] == "hybrid_rrf_rerank"

        # Top chunk should be the margin lending chunk with full provenance fields
        top = data["retrieved_chunks"][0]
        assert top["chunk_id"] == "nrb_ud_margin_ne_c004"
        assert top["title"] == "NRB Unified Directive Margin Lending"
        assert top["bm25_rank"] is not None
        assert top["dense_rank"] is not None
        assert top["rrf_score"] is not None
        assert top["rerank_score"] is not None
        assert top["rerank_prob"] is not None

        # Citation verification separates verified vs hallucinated
        assert data["verified_citations"] == ["nrb_ud_margin_ne_c004"]
        assert data["hallucinated_citations"] == ["ghost_doc_c999"]
        assert data["usage"]["total_tokens"] == 165
        assert data["timings_ms"]["total"] >= 0.0


def test_query_romanized_normalizes_with_groq_and_falls_back_on_error() -> None:
    # 1) Normal Groq normalization path
    app = create_app(engine=_build_engine(normalizer_fail=False))
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={"query": "share dhito karja ko limit kati chha?", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["detected_script"] == "romanized"
        assert data["provenance"]["was_normalized"] is True
        assert data["provenance"]["normalization_method"] == "groq_llm"
        assert data["provenance"]["normalized_query"] == "शेयर धितो कर्जाको व्यक्तिगत सीमा कति तोकिएको छ?"
        assert data["usage"]["normalizer_tokens"] == 58

    # 2) Groq error -> automatic rule-based transliterator fallback
    app_fallback = create_app(engine=_build_engine(normalizer_fail=True))
    with TestClient(app_fallback) as client:
        resp = client.post(
            "/query",
            json={"query": "share dhito karja ko limit kati chha?", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["detected_script"] == "romanized"
        assert data["provenance"]["was_normalized"] is True
        assert data["provenance"]["normalization_method"] == "rule_based_fallback"
        assert data["provenance"]["normalization_error"] is not None
        assert "शेयर धितो कर्जा" in data["provenance"]["normalized_query"]


def test_query_english_script_aware_vs_naive_rrf_comparison() -> None:
    app = create_app(engine=_build_engine())
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={
                "query": "What is the individual limit for margin lending?",
                "top_k": 3,
                "rrf_mode": "script_aware",
                "include_rrf_comparison": True,
                "use_reranker": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["detected_script"] == "english"
        assert data["provenance"]["bm25_weight_applied"] == 0.0
        assert data["provenance"]["dense_weight_applied"] == 1.0
        assert data["provenance"]["reranker_applied"] is False
        assert data["provenance"]["retrieval_mode"] == "hybrid_rrf"

        # Script-Aware puts true margin chunk #1 without ASCII BM25 noise
        assert data["retrieved_chunks"][0]["chunk_id"] == "nrb_ud_margin_ne_c004"
        assert data["retrieved_chunks"][0]["bm25_rank"] is None

        # Naive comparison includes the stray-ASCII BM25 hit
        comp = data["rrf_comparison_chunks"]
        assert comp is not None
        assert len(comp) == 3
        comp_ids = [c["chunk_id"] for c in comp]
        assert "nepse_noise_ascii_c099" in comp_ids
        noise_chunk = next(c for c in comp if c["chunk_id"] == "nepse_noise_ascii_c099")
        assert noise_chunk["bm25_rank"] == 1


def test_query_unanswerable_refusal_and_bm25_only_mode() -> None:
    refusal_payload = {
        "answer": "Information not found in the provided regulatory documents.",
        "citations": [],
        "is_answerable": False,
        "confidence": "high",
    }
    app = create_app(
        engine=_build_engine(
            with_dense=False,
            with_reranker=False,
            answer_payload=refusal_payload,
        )
    )
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["retrieval_mode"] == "bm25_only"
        assert h["dense_available"] is False
        assert h["reranker_available"] is False

        resp = client.post(
            "/query",
            json={"query": "What is today's Nabil Bank share price on NEPSE?", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_refusal"] is True
        assert data["is_answerable"] is False
        assert data["verified_citations"] == []
        assert data["provenance"]["retrieval_mode"] == "bm25_only"
        assert data["provenance"]["bm25_weight_applied"] == 1.0
        assert data["provenance"]["dense_weight_applied"] == 0.0


def test_query_validation_errors() -> None:
    app = create_app(engine=_build_engine())
    with TestClient(app) as client:
        assert client.post("/query", json={"query": ""}).status_code == 422
        assert client.post("/query", json={"query": "ok", "top_k": 0}).status_code == 422
        assert (
            client.post("/query", json={"query": "ok", "rrf_mode": "invalid"}).status_code
            == 422
        )


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_query_stream_sse_tokens_and_verified_done_event(provider: str) -> None:
    app = create_app(engine=_build_engine())
    with TestClient(app) as client:
        resp = client.post(
            "/query/stream",
            json={
                "query": "What is the individual limit for margin lending?",
                "top_k": 3,
                "provider": provider,
                "include_rrf_comparison": True,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse_stream(resp.text)
        names = [name for name, _ in events]
        assert names[0] == "retrieval"
        assert "token" in names
        assert names[-1] == "done"

        retrieval_evt = events[0][1]
        assert retrieval_evt["detected_script"] == "english"
        assert len(retrieval_evt["retrieved_chunks"]) == 3
        assert retrieval_evt["rrf_comparison_chunks"] is not None

        streamed_text = "".join(data["text"] for name, data in events if name == "token")
        done_evt = events[-1][1]
        assert streamed_text == done_evt["answer"]
        assert done_evt["provider"] == provider
        assert done_evt["verified_citations"] == ["nrb_ud_margin_ne_c004"]
        assert done_evt["hallucinated_citations"] == []
        assert done_evt["is_answerable"] is True
        assert done_evt["is_refusal"] is False
        assert done_evt["usage"]["total_tokens"] > 0


def test_query_stream_upstream_error_emits_error_and_done() -> None:
    app = create_app(engine=_build_engine(stream_error_status=500))
    with TestClient(app) as client:
        resp = client.post(
            "/query/stream",
            json={"query": "What is the policy rate?"},
        )
        assert resp.status_code == 200
        events = _parse_sse_stream(resp.text)
        names = [name for name, _ in events]
        assert "retrieval" in names
        assert "error" in names
        assert names[-1] == "done"
        done_evt = events[-1][1]
        assert done_evt["error"] is not None
