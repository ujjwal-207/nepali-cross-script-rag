export type ScriptType = "devanagari" | "romanized" | "english";
export type RRFMode = "script_aware" | "naive";
export type ResponseLanguage = "auto" | "nepali" | "english" | "romanized";
export type ProviderName = "gemini" | "groq" | "vercel";

export interface QueryRequest {
  query: string;
  top_k: number;
  rrf_mode: RRFMode;
  include_rrf_comparison: boolean;
  use_normalization: boolean;
  use_reranker: boolean;
  response_language: ResponseLanguage;
  provider?: ProviderName | null;
  model?: string | null;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  source: string;
  language: string;
  page: number;
  section: string;
  text: string;
  rank: number;
  score: number;
  bm25_rank: number | null;
  bm25_score: number | null;
  dense_rank: number | null;
  dense_score: number | null;
  rrf_rank: number | null;
  rrf_score: number | null;
  rerank_rank: number | null;
  rerank_score: number | null;
  rerank_prob: number | null;
}

export interface StageTimingsMs {
  normalize: number;
  bm25: number;
  dense: number;
  rrf: number;
  rerank: number;
  retrieve: number;
  generate: number;
  total: number;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  normalizer_tokens: number;
}

export interface RetrievalProvenance {
  retrieval_mode: string;
  rrf_mode: RRFMode;
  bm25_weight_applied: number;
  dense_weight_applied: number;
  reranker_applied: boolean;
  reranker_model: string | null;
  dense_model: string | null;
  normalization_method: string;
  retrieval_query: string;
  normalized_query: string | null;
  was_normalized: boolean;
  normalization_error: string | null;
}

export interface QueryResponse {
  query: string;
  detected_script: ScriptType;
  response_language: string;
  answer: string;
  is_answerable: boolean;
  is_refusal: boolean;
  confidence: string;
  citations: string[];
  inline_citations: string[];
  verified_citations: string[];
  hallucinated_citations: string[];
  retrieved_chunks: RetrievedChunk[];
  rrf_comparison_chunks: RetrievedChunk[] | null;
  provenance: RetrievalProvenance;
  timings_ms: StageTimingsMs;
  usage: TokenUsage;
  provider: string;
  model: string;
  error: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  corpus_size: number;
  languages: string[];
  retrieval_mode: string;
  dense_available: boolean;
  dense_model: string | null;
  reranker_available: boolean;
  reranker_model: string | null;
  normalizer_mode: string;
  default_provider: string;
  default_model: string;
  uptime_seconds: number;
}

export interface ExampleQueryItem {
  id: string;
  topic: string;
  authority: string;
  is_unanswerable: boolean;
  devanagari: string;
  romanized: string;
  english: string;
}

export interface RetrievalStreamEvent {
  query: string;
  detected_script: ScriptType;
  provenance: RetrievalProvenance;
  timings_ms: StageTimingsMs;
  retrieved_chunks: RetrievedChunk[];
  rrf_comparison_chunks: RetrievedChunk[] | null;
}
