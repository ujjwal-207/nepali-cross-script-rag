"""Pydantic request and response schemas for the Cross-Script RAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ScriptType = Literal["devanagari", "romanized", "english"]
RRFMode = Literal["script_aware", "naive"]
ResponseLanguage = Literal["auto", "nepali", "english", "romanized"]
ProviderName = Literal["gemini", "groq", "vercel"]


class QueryRequest(BaseModel):
    """Input payload for POST /query and POST /query/stream."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="User question in Devanagari Nepali, Romanized Nepali, or English.",
        examples=[
            "मार्जिन कर्जाको व्यक्तिगत सीमा कति हो?",
            "margin lending ko individual limit kati chha?",
            "What is the individual limit for margin lending?",
        ],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of final regulatory chunks to pass to generation.",
    )
    rrf_mode: RRFMode = Field(
        default="script_aware",
        description="RRF fusion mode: 'script_aware' gates off lexical BM25 on non-Devanagari queries; 'naive' always fuses BM25 + dense.",
    )
    include_rrf_comparison: bool = Field(
        default=False,
        description="If true and dense retrieval is active, also return top-k chunks under the opposite RRF mode for Glass-Box comparison.",
    )
    use_normalization: bool = Field(
        default=True,
        description="Normalize Romanized Nepali queries to Devanagari before retrieval.",
    )
    use_reranker: bool = Field(
        default=True,
        description="Apply cross-encoder reranking when a reranker model is loaded.",
    )
    response_language: ResponseLanguage = Field(
        default="auto",
        description="Target answer language ('auto' answers Devanagari in Nepali, Romanized/English in English).",
    )
    provider: ProviderName | None = Field(
        default=None,
        description="Optional LLM provider override ('gemini', 'groq', or 'vercel').",
    )
    model: str | None = Field(
        default=None,
        description="Optional model ID or alias override (e.g., 'gemini-3.5-flash-lite', 'qwen/qwen3.8-27b').",
    )


class RetrievedChunkSchema(BaseModel):
    """Retrieved regulatory chunk with full Glass-Box score & rank provenance."""

    chunk_id: str
    doc_id: str = ""
    title: str = ""
    source: str = ""
    language: str = "ne"
    page: int = 0
    section: str = ""
    text: str
    rank: int
    score: float
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None
    rerank_prob: float | None = None


class StageTimingsMs(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    normalize: float = 0.0
    bm25: float = 0.0
    dense: float = 0.0
    rrf: float = 0.0
    rerank: float = 0.0
    retrieve: float = 0.0
    generate: float = 0.0
    total: float = 0.0


class TokenUsageSchema(BaseModel):
    """LLM token consumption for generation and optional query normalization."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    normalizer_tokens: int = 0


class RetrievalProvenance(BaseModel):
    """Transparent Glass-Box metadata explaining exactly how retrieval ran."""

    retrieval_mode: str
    rrf_mode: RRFMode
    bm25_weight_applied: float
    dense_weight_applied: float
    reranker_applied: bool
    reranker_model: str | None = None
    dense_model: str | None = None
    normalization_method: str = "none"
    retrieval_query: str
    normalized_query: str | None = None
    was_normalized: bool = False
    normalization_error: str | None = None


class QueryResponse(BaseModel):
    """Full grounded RAG answer with verified citations and Glass-Box provenance."""

    query: str
    detected_script: ScriptType
    response_language: str
    answer: str
    is_answerable: bool
    is_refusal: bool
    confidence: str
    citations: list[str]
    inline_citations: list[str]
    verified_citations: list[str]
    hallucinated_citations: list[str]
    retrieved_chunks: list[RetrievedChunkSchema]
    rrf_comparison_chunks: list[RetrievedChunkSchema] | None = None
    provenance: RetrievalProvenance
    timings_ms: StageTimingsMs
    usage: TokenUsageSchema
    provider: str
    model: str
    error: str | None = None


class HealthResponse(BaseModel):
    """System readiness and loaded component inventory."""

    status: Literal["ok", "degraded"]
    corpus_size: int
    languages: list[str]
    retrieval_mode: str
    dense_available: bool
    dense_model: str | None = None
    reranker_available: bool
    reranker_model: str | None = None
    normalizer_mode: str
    default_provider: str
    default_model: str
    uptime_seconds: float


class ExampleQueryItem(BaseModel):
    """Curated cross-script example for the interactive UI switcher."""

    id: str
    topic: str
    authority: str
    is_unanswerable: bool = False
    devanagari: str
    romanized: str
    english: str


class ExamplesResponse(BaseModel):
    """List of curated 3-script example queries."""

    examples: list[ExampleQueryItem]
