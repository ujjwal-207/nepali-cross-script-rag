"""Pluggable Cross-Script RAG Service Engine for FastAPI.

Orchestrates:
  1. Script detection (Devanagari / Romanized Nepali / English)
  2. Romanized query normalization (Groq LLM -> Devanagari, with rule-based fallback)
  3. First-stage retrieval:
     - Lexical BM25 (always available, Devanagari-aware tokenizer)
     - Dense BGE-M3 FAISS IndexFlatIP (when live encoder is loaded or injected)
     - Script-Aware vs. Naive Reciprocal Rank Fusion (RRF) with optional comparison
  4. Second-stage cross-encoder reranking (BAAI/bge-reranker-v2-m3, toggleable)
  5. Grounded generation & SSE streaming (Gemini default / Groq / Vercel) with
     deterministic code-computed citation verification.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from api.schemas import (
    ExampleQueryItem,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievalProvenance,
    RetrievedChunkSchema,
    StageTimingsMs,
    TokenUsageSchema,
)
from src.generation.rag_pipeline import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_VERCEL_MODEL,
    GroundedRAGPipeline,
    detect_query_script,
    resolve_model_name,
)
from src.retrieval.bm25 import BM25Retriever, RetrievedChunk, load_corpus
from src.retrieval.dense import DenseRetriever, format_query, get_model_spec
from src.retrieval.hybrid import (
    HybridRetrievedChunk,
    has_devanagari_script,
    reciprocal_rank_fusion,
)
from src.retrieval.query_normalizer import (
    DEFAULT_GROQ_MODEL as DEFAULT_NORMALIZER_MODEL,
    GroqQueryNormalizer,
)
from src.retrieval.reranker import (
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    RerankedChunk,
)
from src.retrieval.roman_transliterator import DeterministicRomanTransliterator

logger = logging.getLogger(__name__)

DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DEFAULT_DENSE_ARTIFACT_DIR = Path("data/processed/embeddings/bge-m3")
DEFAULT_LANGUAGES: tuple[str, ...] = ("ne",)
DEFAULT_CANDIDATE_K = 100
DEFAULT_RERANK_CANDIDATES = 25
DEFAULT_RRF_K = 60

CURATED_EXAMPLES: tuple[ExampleQueryItem, ...] = (
    ExampleQueryItem(
        id="margin_lending_limit",
        topic="Margin Lending Individual Limit",
        authority="NRB",
        devanagari="शेयर धितो कर्जाको व्यक्तिगत सीमा कति तोकिएको छ?",
        romanized="share dhito karja ko individual limit kati tokeko chha?",
        english="What is the individual limit set for share collateral (margin) loans?",
    ),
    ExampleQueryItem(
        id="policy_bank_rate",
        topic="NRB Monetary Policy Rates (FY 2082/83)",
        authority="NRB",
        devanagari="आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा नीतिगत दर र बैंकदर कति तोकिएको छ?",
        romanized="2082/83 ko monetary policy ma policy rate ra bank rate kati tokeko cha?",
        english="What are the policy rate and bank rate set in the FY 2082/83 Monetary Policy?",
    ),
    ExampleQueryItem(
        id="sebon_ipo_allotment",
        topic="SEBON Public Issue & Allotment Rules",
        authority="SEBON",
        devanagari="सार्वजनिक निष्कासन (आईपीओ) मा धितोपत्र बाँडफाँड कति दिनभित्र गरिसक्नुपर्छ?",
        romanized="IPO ma share badfad kati din bhitra garnuparcha?",
        english="Within how many days must securities allotment be completed for a public issue (IPO)?",
    ),
    ExampleQueryItem(
        id="unanswerable_live_price",
        topic="Unanswerable Guardrail (Live Stock Price)",
        authority="Refusal Test",
        is_unanswerable=True,
        devanagari="आज नेप्सेमा नबिल बैंकको शेयर मूल्य कति छ?",
        romanized="aaja NEPSE ma Nabil Bank ko share price kati chha?",
        english="What is today's share price of Nabil Bank on NEPSE?",
    ),
)


@dataclass
class RetrievalBundle:
    """Internal container returned by RAGServiceEngine.retrieve()."""

    detected_script: str
    chunks: list[RetrievedChunkSchema]
    comparison_chunks: list[RetrievedChunkSchema] | None
    provenance: RetrievalProvenance
    timings: StageTimingsMs
    normalizer_tokens: int


def _parse_tri_bool(raw: str | None, default: str = "auto") -> str:
    if not raw:
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return "true"
    if val in ("0", "false", "no", "off"):
        return "false"
    return "auto"


def _build_live_bge_encoder(model_key: str, device: str | None = None):
    """Try loading a SentenceTransformer query encoder for precomputed FAISS artifacts."""
    from sentence_transformers import SentenceTransformer

    spec = get_model_spec(model_key)
    model = SentenceTransformer(spec.model_name, device=device)
    model.max_seq_length = spec.max_seq_length

    def _encode_queries(queries: Sequence[str]):
        formatted = [format_query(q, spec) for q in queries]
        return model.encode(
            formatted,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return _encode_queries, spec.model_name


class RAGServiceEngine:
    """Thread-safe, pluggable Cross-Script RAG engine loaded once at FastAPI startup."""

    def __init__(
        self,
        *,
        bm25: BM25Retriever,
        title_by_chunk_id: dict[str, str],
        languages: Sequence[str] = DEFAULT_LANGUAGES,
        dense: DenseRetriever | None = None,
        dense_model_name: str | None = None,
        reranker: CrossEncoderReranker | None = None,
        normalizer: GroqQueryNormalizer | None = None,
        default_provider: str = "gemini",
        default_model: str | None = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        rrf_k: int = DEFAULT_RRF_K,
        env_path: str | Path = ".env",
        generator_factory: Callable[[str, str | None], GroundedRAGPipeline] | None = None,
    ) -> None:
        self.bm25 = bm25
        self.title_by_chunk_id = title_by_chunk_id
        self.languages = list(languages)
        self.dense = dense
        self.dense_model_name = dense_model_name or (
            dense.model_spec.model_name if dense and dense.model_spec else None
        )
        self.reranker = reranker
        self.normalizer = normalizer
        self.default_provider = default_provider.strip().lower()
        provider_defaults = {
            "gemini": DEFAULT_GEMINI_MODEL,
            "groq": DEFAULT_GROQ_MODEL,
            "vercel": DEFAULT_VERCEL_MODEL,
        }
        if self.default_provider not in provider_defaults:
            raise ValueError(
                f"Unsupported default_provider={default_provider!r}. "
                f"Choose from {sorted(provider_defaults)}."
            )
        self.default_model = resolve_model_name(
            default_model or provider_defaults[self.default_provider]
        )
        self.candidate_k = candidate_k
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k
        self.env_path = Path(env_path)
        self._generator_factory = generator_factory
        self._generator_cache: dict[tuple[str, str], GroundedRAGPipeline] = {}
        self._fallback_transliterator = DeterministicRomanTransliterator(use_glossary=True)
        self._started_at = time.monotonic()

    @classmethod
    def from_env(cls) -> RAGServiceEngine:
        """Construct the production/dev engine from environment variables."""
        chunks_path = Path(os.environ.get("RAG_CHUNKS_PATH", str(DEFAULT_CHUNKS_PATH)))
        dense_dir = Path(
            os.environ.get("RAG_DENSE_ARTIFACT_DIR", str(DEFAULT_DENSE_ARTIFACT_DIR))
        )
        dense_model_key = os.environ.get("RAG_DENSE_MODEL", "bge-m3")
        reranker_model_name = os.environ.get("RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        enable_dense = _parse_tri_bool(os.environ.get("RAG_ENABLE_DENSE"), default="auto")
        enable_reranker = _parse_tri_bool(os.environ.get("RAG_ENABLE_RERANKER"), default="auto")
        default_provider = os.environ.get("RAG_DEFAULT_PROVIDER", "gemini")
        default_model = os.environ.get("RAG_DEFAULT_MODEL") or None
        normalizer_model = os.environ.get("RAG_NORMALIZER_MODEL", DEFAULT_NORMALIZER_MODEL)
        rerank_candidates = int(
            os.environ.get("RAG_RERANK_CANDIDATES", str(DEFAULT_RERANK_CANDIDATES))
        )
        device = os.environ.get("RAG_DEVICE") or None
        env_path = Path(os.environ.get("RAG_ENV_PATH", ".env"))

        chunks = load_corpus(chunks_path, languages=DEFAULT_LANGUAGES)
        bm25 = BM25Retriever(chunks)
        title_by_chunk_id = {c["chunk_id"]: str(c.get("title", "")) for c in chunks}
        logger.info("Loaded BM25 index over %d Nepali chunks from %s", len(chunks), chunks_path)

        # Optional live Dense BGE-M3 retriever backed by precomputed FAISS artifacts
        dense: DenseRetriever | None = None
        dense_model_name: str | None = None
        if enable_dense != "false" and dense_dir.exists():
            try:
                encoder, dense_model_name = _build_live_bge_encoder(
                    dense_model_key, device=device
                )
                dense = DenseRetriever.from_artifacts(
                    dense_dir,
                    chunks_path,
                    languages=DEFAULT_LANGUAGES,
                    query_encoder=encoder,
                )
                logger.info(
                    "Loaded live DenseRetriever (%s) with precomputed FAISS artifacts from %s",
                    dense_model_name,
                    dense_dir,
                )
            except ImportError:
                if enable_dense == "true":
                    raise
                logger.warning(
                    "sentence-transformers not installed; running honestly in bm25_only mode."
                )
            except Exception as exc:
                if enable_dense == "true":
                    raise
                logger.warning("Failed to initialize live DenseRetriever: %s", exc)

        # Optional live Cross-Encoder Reranker
        reranker: CrossEncoderReranker | None = None
        if enable_reranker != "false":
            try:
                reranker = CrossEncoderReranker.from_model(
                    model_name=reranker_model_name,
                    device=device,
                )
                logger.info("Loaded CrossEncoderReranker (%s)", reranker_model_name)
            except ImportError:
                if enable_reranker == "true":
                    raise
                logger.warning(
                    "sentence-transformers/torch not installed; reranker disabled."
                )
            except Exception as exc:
                if enable_reranker == "true":
                    raise
                logger.warning("Failed to initialize CrossEncoderReranker: %s", exc)

        # Optional Groq LLM query normalizer (falls back to rule-based transliterator)
        normalizer: GroqQueryNormalizer | None = None
        try:
            normalizer = GroqQueryNormalizer(
                model=normalizer_model,
                env_path=env_path,
                fallback_on_error=False,
            )
            logger.info("Initialized GroqQueryNormalizer (%s)", normalizer_model)
        except ValueError:
            logger.warning(
                "GROQ_API_KEY not configured; Romanized normalization will use rule-based fallback."
            )

        return cls(
            bm25=bm25,
            title_by_chunk_id=title_by_chunk_id,
            languages=DEFAULT_LANGUAGES,
            dense=dense,
            dense_model_name=dense_model_name,
            reranker=reranker,
            normalizer=normalizer,
            default_provider=default_provider,
            default_model=default_model,
            rerank_candidates=rerank_candidates,
            env_path=env_path,
        )

    @property
    def retrieval_mode(self) -> str:
        if self.dense is not None and self.reranker is not None:
            return "hybrid_rrf_rerank"
        if self.dense is not None:
            return "hybrid_rrf"
        if self.reranker is not None:
            return "bm25_rerank"
        return "bm25_only"

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            corpus_size=self.bm25.corpus_size,
            languages=list(self.languages),
            retrieval_mode=self.retrieval_mode,
            dense_available=self.dense is not None,
            dense_model=self.dense_model_name if self.dense is not None else None,
            reranker_available=self.reranker is not None,
            reranker_model=self.reranker.model_name if self.reranker is not None else None,
            normalizer_mode=(
                f"groq:{self.normalizer.model}"
                if self.normalizer is not None
                else "rule_based_fallback"
            ),
            default_provider=self.default_provider,
            default_model=self.default_model,
            uptime_seconds=round(time.monotonic() - self._started_at, 2),
        )

    def _get_generator(
        self, provider: str | None, model: str | None
    ) -> GroundedRAGPipeline:
        resolved_provider = (provider or self.default_provider).strip().lower()
        provider_defaults = {
            "gemini": DEFAULT_GEMINI_MODEL,
            "groq": DEFAULT_GROQ_MODEL,
            "vercel": DEFAULT_VERCEL_MODEL,
        }
        if resolved_provider not in provider_defaults:
            raise ValueError(
                f"Unsupported provider {resolved_provider!r}. "
                f"Choose from {sorted(provider_defaults)}."
            )
        if model:
            resolved_model = resolve_model_name(model)
        elif resolved_provider == self.default_provider:
            resolved_model = self.default_model
        else:
            resolved_model = resolve_model_name(provider_defaults[resolved_provider])

        if self._generator_factory is not None:
            return self._generator_factory(resolved_provider, resolved_model)

        cache_key = (resolved_provider, resolved_model)
        if cache_key not in self._generator_cache:
            self._generator_cache[cache_key] = GroundedRAGPipeline(
                provider=resolved_provider,
                model=resolved_model,
                env_path=self.env_path,
            )
        return self._generator_cache[cache_key]

    def _to_chunk_schema(
        self,
        item: RetrievedChunk | HybridRetrievedChunk | RerankedChunk,
    ) -> RetrievedChunkSchema:
        title = self.title_by_chunk_id.get(item.chunk_id, "")
        if isinstance(item, RerankedChunk):
            return RetrievedChunkSchema(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                title=title,
                source=item.source,
                language=item.language,
                page=item.page,
                section=item.section,
                text=item.text,
                rank=item.rank,
                score=round(float(item.score), 6),
                bm25_rank=item.bm25_rank,
                bm25_score=(
                    round(float(item.bm25_score), 6) if item.bm25_score is not None else None
                ),
                dense_rank=item.dense_rank,
                dense_score=(
                    round(float(item.dense_score), 6) if item.dense_score is not None else None
                ),
                rrf_rank=item.initial_rank,
                rrf_score=round(float(item.initial_score), 6),
                rerank_rank=item.rank,
                rerank_score=round(float(item.score), 6),
                rerank_prob=round(float(item.prob), 6),
            )
        if isinstance(item, HybridRetrievedChunk):
            return RetrievedChunkSchema(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                title=title,
                source=item.source,
                language=item.language,
                page=item.page,
                section=item.section,
                text=item.text,
                rank=item.rank,
                score=round(float(item.score), 6),
                bm25_rank=item.bm25_rank,
                bm25_score=(
                    round(float(item.bm25_score), 6) if item.bm25_score is not None else None
                ),
                dense_rank=item.dense_rank,
                dense_score=(
                    round(float(item.dense_score), 6) if item.dense_score is not None else None
                ),
                rrf_rank=item.rank,
                rrf_score=round(float(item.score), 6),
            )
        return RetrievedChunkSchema(
            chunk_id=item.chunk_id,
            doc_id=item.doc_id,
            title=title,
            source=item.source,
            language=item.language,
            page=item.page,
            section=item.section,
            text=item.text,
            rank=item.rank,
            score=round(float(item.score), 6),
            bm25_rank=item.rank,
            bm25_score=round(float(item.score), 6),
        )

    def retrieve(self, req: QueryRequest) -> RetrievalBundle:
        """Execute full Glass-Box retrieval with per-stage timing and provenance."""
        t_retrieve_start = time.perf_counter()
        raw_query = req.query.strip()
        detected_script = detect_query_script(raw_query)

        # Stage 1: Romanized Query Normalization
        retrieval_query = raw_query
        normalized_query: str | None = None
        was_normalized = False
        normalization_method = "none"
        normalization_error: str | None = None
        norm_ms = 0.0
        normalizer_tokens = 0

        if req.use_normalization and detected_script == "romanized":
            t_norm = time.perf_counter()
            if self.normalizer is not None:
                try:
                    norm_res = self.normalizer.normalize(raw_query)
                    norm_ms = round((time.perf_counter() - t_norm) * 1000.0, 2)
                    if norm_res.was_normalized and norm_res.normalized_query:
                        retrieval_query = norm_res.normalized_query
                        normalized_query = norm_res.normalized_query
                        was_normalized = True
                        normalization_method = "groq_llm"
                        normalizer_tokens = norm_res.total_tokens
                except Exception as exc:
                    normalization_error = str(exc)
                    logger.warning(
                        "Groq normalization failed (%s); falling back to rule-based transliterator.",
                        exc,
                    )
                    trans = self._fallback_transliterator.transliterate(raw_query)
                    norm_ms = round((time.perf_counter() - t_norm) * 1000.0, 2)
                    retrieval_query = trans.transliterated_query
                    normalized_query = trans.transliterated_query
                    was_normalized = True
                    normalization_method = "rule_based_fallback"
            else:
                trans = self._fallback_transliterator.transliterate(raw_query)
                norm_ms = round((time.perf_counter() - t_norm) * 1000.0, 2)
                retrieval_query = trans.transliterated_query
                normalized_query = trans.transliterated_query
                was_normalized = True
                normalization_method = "rule_based"

        # Stage 2: First-Stage Retrieval (BM25 + optional Dense + RRF)
        pool_k = max(self.candidate_k, self.rerank_candidates, req.top_k)
        has_dense = self.dense is not None
        is_script_aware = req.rrf_mode == "script_aware"

        if has_dense:
            bm25_weight = (
                0.0
                if (is_script_aware and not has_devanagari_script(retrieval_query))
                else 1.0
            )
            dense_weight = 1.0
        else:
            # Honest fallback when dense encoder is unavailable: keep BM25 active
            bm25_weight = 1.0
            dense_weight = 0.0

        need_bm25 = bm25_weight > 0.0 or (req.include_rrf_comparison and has_dense)
        t_bm25 = time.perf_counter()
        bm25_hits = self.bm25.retrieve(retrieval_query, top_k=pool_k) if need_bm25 else []
        bm25_ms = round((time.perf_counter() - t_bm25) * 1000.0, 2) if need_bm25 else 0.0

        dense_hits: list[RetrievedChunk] = []
        dense_ms = 0.0
        if has_dense and self.dense is not None:
            t_dense = time.perf_counter()
            dense_hits = self.dense.retrieve(retrieval_query, top_k=pool_k)
            dense_ms = round((time.perf_counter() - t_dense) * 1000.0, 2)

        t_rrf = time.perf_counter()
        rerank_pool_k = max(self.rerank_candidates, req.top_k)
        comparison_chunks: list[RetrievedChunkSchema] | None = None

        if has_dense:
            first_stage: list[RetrievedChunk | HybridRetrievedChunk] = list(
                reciprocal_rank_fusion(
                    bm25_hits,
                    dense_hits,
                    rrf_k=self.rrf_k,
                    bm25_weight=bm25_weight,
                    dense_weight=dense_weight,
                    drop_zero_score_lexical=True,
                    top_k=rerank_pool_k,
                )
            )
            if req.include_rrf_comparison:
                alt_bm25_weight = (
                    1.0
                    if is_script_aware
                    else (0.0 if not has_devanagari_script(retrieval_query) else 1.0)
                )
                alt_fused = reciprocal_rank_fusion(
                    bm25_hits,
                    dense_hits,
                    rrf_k=self.rrf_k,
                    bm25_weight=alt_bm25_weight,
                    dense_weight=1.0,
                    drop_zero_score_lexical=True,
                    top_k=req.top_k,
                )
                comparison_chunks = [self._to_chunk_schema(ch) for ch in alt_fused]
            rrf_ms = round((time.perf_counter() - t_rrf) * 1000.0, 2)
        else:
            # Drop zero-score BM25 noise unless everything scored 0
            positive_bm25 = [h for h in bm25_hits if h.score > 0.0]
            first_stage = list((positive_bm25 or bm25_hits)[:rerank_pool_k])
            rrf_ms = 0.0

        # Stage 3: Optional Cross-Encoder Reranking
        rerank_ms = 0.0
        reranker_applied = False
        final_items: Sequence[RetrievedChunk | HybridRetrievedChunk | RerankedChunk]

        if req.use_reranker and self.reranker is not None and first_stage:
            t_rerank = time.perf_counter()
            final_items = self.reranker.rerank(
                retrieval_query,
                first_stage[: self.rerank_candidates],
                top_k=req.top_k,
            )
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)
            reranker_applied = True
        else:
            final_items = first_stage[: req.top_k]

        retrieve_ms = round((time.perf_counter() - t_retrieve_start) * 1000.0, 2)
        chunk_schemas = [self._to_chunk_schema(ch) for ch in final_items]

        if has_dense and reranker_applied:
            active_mode = "hybrid_rrf_rerank"
        elif has_dense:
            active_mode = "hybrid_rrf"
        elif reranker_applied:
            active_mode = "bm25_rerank"
        else:
            active_mode = "bm25_only"

        provenance = RetrievalProvenance(
            retrieval_mode=active_mode,
            rrf_mode=req.rrf_mode,
            bm25_weight_applied=bm25_weight,
            dense_weight_applied=dense_weight,
            reranker_applied=reranker_applied,
            reranker_model=(
                self.reranker.model_name if reranker_applied and self.reranker else None
            ),
            dense_model=self.dense_model_name if has_dense else None,
            normalization_method=normalization_method,
            retrieval_query=retrieval_query,
            normalized_query=normalized_query,
            was_normalized=was_normalized,
            normalization_error=normalization_error,
        )
        timings = StageTimingsMs(
            normalize=norm_ms,
            bm25=bm25_ms,
            dense=dense_ms,
            rrf=rrf_ms,
            rerank=rerank_ms,
            retrieve=retrieve_ms,
        )
        return RetrievalBundle(
            detected_script=detected_script,
            chunks=chunk_schemas,
            comparison_chunks=comparison_chunks,
            provenance=provenance,
            timings=timings,
            normalizer_tokens=normalizer_tokens,
        )

    def query(self, req: QueryRequest) -> QueryResponse:
        """Run full synchronous RAG (retrieve + grounded generation)."""
        t_total = time.perf_counter()
        bundle = self.retrieve(req)
        generator = self._get_generator(req.provider, req.model)
        gen = generator.generate(
            req.query.strip(),
            [ch.model_dump() for ch in bundle.chunks],
            query_script=bundle.detected_script,
            response_language=req.response_language,
            raise_on_error=False,
        )
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        timings = StageTimingsMs(
            normalize=bundle.timings.normalize,
            bm25=bundle.timings.bm25,
            dense=bundle.timings.dense,
            rrf=bundle.timings.rrf,
            rerank=bundle.timings.rerank,
            retrieve=bundle.timings.retrieve,
            generate=gen.latency_ms,
            total=total_ms,
        )
        usage = TokenUsageSchema(
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            total_tokens=gen.total_tokens,
            normalizer_tokens=bundle.normalizer_tokens,
        )
        return QueryResponse(
            query=req.query.strip(),
            detected_script=bundle.detected_script,  # type: ignore[arg-type]
            response_language=gen.response_language,
            answer=gen.answer,
            is_answerable=gen.is_answerable,
            is_refusal=gen.is_refusal,
            confidence=gen.confidence,
            citations=list(gen.citations),
            inline_citations=list(gen.inline_citations),
            verified_citations=list(gen.verified_citations),
            hallucinated_citations=list(gen.hallucinated_citations),
            retrieved_chunks=bundle.chunks,
            rrf_comparison_chunks=bundle.comparison_chunks,
            provenance=bundle.provenance,
            timings_ms=timings,
            usage=usage,
            provider=gen.provider,
            model=gen.model,
            error=gen.error,
        )

    def stream_query(self, req: QueryRequest) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield structured Glass-Box SSE events: retrieval -> token* -> done."""
        t_total = time.perf_counter()
        bundle = self.retrieve(req)

        yield (
            "retrieval",
            {
                "query": req.query.strip(),
                "detected_script": bundle.detected_script,
                "provenance": bundle.provenance.model_dump(),
                "timings_ms": bundle.timings.model_dump(),
                "retrieved_chunks": [ch.model_dump() for ch in bundle.chunks],
                "rrf_comparison_chunks": (
                    [ch.model_dump() for ch in bundle.comparison_chunks]
                    if bundle.comparison_chunks is not None
                    else None
                ),
            },
        )

        generator = self._get_generator(req.provider, req.model)
        final_gen = None
        for event_type, payload in generator.generate_stream(
            req.query.strip(),
            [ch.model_dump() for ch in bundle.chunks],
            query_script=bundle.detected_script,
            response_language=req.response_language,
        ):
            if event_type == "token":
                yield ("token", {"text": payload})
            elif event_type == "result":
                final_gen = payload

        if final_gen is None:
            yield ("error", {"detail": "Generation stream ended without a final result."})
            return

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        timings = StageTimingsMs(
            normalize=bundle.timings.normalize,
            bm25=bundle.timings.bm25,
            dense=bundle.timings.dense,
            rrf=bundle.timings.rrf,
            rerank=bundle.timings.rerank,
            retrieve=bundle.timings.retrieve,
            generate=final_gen.latency_ms,
            total=total_ms,
        )
        usage = TokenUsageSchema(
            prompt_tokens=final_gen.prompt_tokens,
            completion_tokens=final_gen.completion_tokens,
            total_tokens=final_gen.total_tokens,
            normalizer_tokens=bundle.normalizer_tokens,
        )
        response = QueryResponse(
            query=req.query.strip(),
            detected_script=bundle.detected_script,  # type: ignore[arg-type]
            response_language=final_gen.response_language,
            answer=final_gen.answer,
            is_answerable=final_gen.is_answerable,
            is_refusal=final_gen.is_refusal,
            confidence=final_gen.confidence,
            citations=list(final_gen.citations),
            inline_citations=list(final_gen.inline_citations),
            verified_citations=list(final_gen.verified_citations),
            hallucinated_citations=list(final_gen.hallucinated_citations),
            retrieved_chunks=bundle.chunks,
            rrf_comparison_chunks=bundle.comparison_chunks,
            provenance=bundle.provenance,
            timings_ms=timings,
            usage=usage,
            provider=final_gen.provider,
            model=final_gen.model,
            error=final_gen.error,
        )
        if final_gen.error:
            yield ("error", {"detail": final_gen.error, "response": response.model_dump()})
        yield ("done", response.model_dump())
