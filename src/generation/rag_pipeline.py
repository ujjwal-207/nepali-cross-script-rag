"""Grounded RAG Generation Module with Structured Citations.

Implements deterministic, citation-verified grounded generation for Nepali
financial regulations (NRB, SEBON, NEPSE, CDSC) across Devanagari, Romanized
Nepali, and English queries.

Design highlights:
  - Zero extra SDK dependencies: talks to Groq (OpenAI-compatible Chat
    Completions) and Google AI Studio (Gemini ``generateContent``) directly via
    ``requests``.
  - Stdlib ``dataclasses`` + strict JSON schema validation (matches the repo's
    existing style in ``src/retrieval/`` and ``src/evaluation/``).
  - Flexible API key management: explicit ``api_key`` / ``api_keys``, custom
    env var name (``api_key_env``), default env vars (``GROQ_API_KEY``,
    ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``), ``.env`` fallback, and optional
    comma-separated key rotation on HTTP 429 rate-limit errors.
  - Grounded prompting with ``temperature=0.0``: answers strictly from provided
    regulatory chunks, cites ``[chunk_id]`` inline and in structured JSON, and
    refuses unanswerable questions cleanly.
  - Code-computed citation verification: checks every structured and inline
    ``[chunk_id]`` against the retrieved context chunks, separating
    ``verified_citations`` from ``hallucinated_citations``.
  - Offline-testable via injectable ``transport`` and ``sleep_fn`` callables.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests

from src.retrieval.hybrid import has_devanagari_script
from src.retrieval.query_normalizer import load_env_key

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
VERCEL_AI_GATEWAY_URL = "https://ai-gateway.vercel.sh/v1/chat/completions"
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_VERCEL_MODEL = "openai/gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

MODEL_ALIASES: dict[str, str] = {
    "llama-3.3-70b": "llama-3.3-70b-versatile",
    "llama-3.1-8b": "llama-3.1-8b-instant",
    "qwen3.8-27b": "qwen/qwen3.8-27b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gemini-flash": "gemini-3.5-flash-lite",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-2.5-flash": "gemini-2.5-flash",
    "gemini-2.0-flash": "gemini-2.0-flash",
}

PROVIDER_DEFAULT_ENV_VARS: dict[str, tuple[str, ...]] = {
    "groq": ("GROQ_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "vercel": ("AI_GATEWAY_API_KEY", "VERCEL_AI_GATEWAY_API_KEY", "VERCEL_AI_API_KEY"),
}

DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_REFUSAL_EN = "Information not found in the provided regulatory documents."
DEFAULT_REFUSAL_NE = "प्रदान गरिएका नियामक कागजातहरूमा यससम्बन्धी जानकारी फेला परेन।"

# Regex helpers for parsing LLM outputs and extracting inline citations
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", flags=re.DOTALL | re.IGNORECASE)
# Matches bracketed chunk IDs like [nrb_mp_2082_83_ne_c018] or grouped [id1, id2]
_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")
_CHUNK_ID_TOKEN_RE = re.compile(r"\b[a-z0-9]+(?:_[a-z0-9]+)+_c\d+\b", flags=re.IGNORECASE)

# Common casual Romanized Nepali markers for lightweight script detection
_ROMANIZED_NEPALI_MARKERS = frozenset(
    {
        "kati",
        "hunchha",
        "huncha",
        "parcha",
        "parchha",
        "parne",
        "garnu",
        "garna",
        "ko",
        "ma",
        "le",
        "ra",
        "ke",
        "kya",
        "kun",
        "kasari",
        "kahile",
        "samma",
        "bhanda",
        "cha",
        "chha",
        "xa",
        "tokeko",
        "tokyo",
        "lagi",
        "aaja",
        "kasko",
        "bata",
        "bhane",
        "hune",
        "din",
        "barsha",
    }
)

_REFUSAL_PHRASES = (
    "information not found",
    "not found in the provided",
    "not mentioned in the provided",
    "cannot be answered from the provided",
    "insufficient information",
    "जानकारी फेला परेन",
    "उल्लेख गरिएको छैन",
    "प्रदान गरिएका कागजात",
)

TransportFn = Callable[
    [str, dict[str, str], dict[str, Any], float],
    tuple[int, Mapping[str, str], dict[str, Any]],
]

StreamTransportFn = Callable[
    [str, dict[str, str], dict[str, Any], float],
    tuple[int, Mapping[str, str], Iterator[str]],
]


class GenerationError(RuntimeError):
    """Base error for grounded generation failures."""


class RateLimitError(GenerationError):
    """Raised when an LLM provider returns HTTP 429 and retries/keys are exhausted."""


class RequestTooLargeError(GenerationError):
    """Raised when an LLM provider returns HTTP 413 (prompt exceeds per-request token cap)."""


class SchemaValidationError(GenerationError):
    """Raised when the LLM output cannot be parsed into the required JSON schema."""


@dataclass(frozen=True)
class ContextChunk:
    """Regulatory text chunk supplied as grounding context to the LLM."""

    chunk_id: str
    text: str
    doc_id: str = ""
    title: str = ""
    source: str = ""
    page: int | None = None
    section: str = ""
    score: float | None = None
    rank: int | None = None

    @classmethod
    def from_obj(cls, obj: Any) -> ContextChunk:
        """Build a ContextChunk from a RetrievedChunk, ContextChunk, or dict."""
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):
            return cls(
                chunk_id=str(obj["chunk_id"]),
                text=str(obj["text"]),
                doc_id=str(obj.get("doc_id", "")),
                title=str(obj.get("title", "")),
                source=str(obj.get("source", "")),
                page=obj.get("page"),
                section=str(obj.get("section", "")),
                score=obj.get("score"),
                rank=obj.get("rank"),
            )
        return cls(
            chunk_id=str(getattr(obj, "chunk_id")),
            text=str(getattr(obj, "text")),
            doc_id=str(getattr(obj, "doc_id", "")),
            title=str(getattr(obj, "title", "")),
            source=str(getattr(obj, "source", "")),
            page=getattr(obj, "page", None),
            section=str(getattr(obj, "section", "")),
            score=getattr(obj, "score", None),
            rank=getattr(obj, "rank", None),
        )


@dataclass(frozen=True)
class GroundedAnswer:
    """Validated structured JSON output produced by the LLM."""

    answer: str
    citations: tuple[str, ...]
    is_answerable: bool
    confidence: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": list(self.citations),
            "is_answerable": self.is_answerable,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class GenerationResult:
    """Full result of a grounded RAG generation call, with verification & telemetry."""

    query: str
    detected_script: str
    response_language: str
    provider: str
    model: str
    answer: str
    is_answerable: bool
    is_refusal: bool
    citations: tuple[str, ...]
    inline_citations: tuple[str, ...]
    verified_citations: tuple[str, ...]
    hallucinated_citations: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    confidence: str = "medium"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    attempts: int = 1
    api_key_index: int = 0
    raw_response: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in (
            "citations",
            "inline_citations",
            "verified_citations",
            "hallucinated_citations",
            "retrieved_chunk_ids",
        ):
            data[key] = list(data[key])
        return data


def resolve_model_name(model: str) -> str:
    """Expand short model aliases while passing full model IDs through unchanged."""
    cleaned = model.strip()
    return MODEL_ALIASES.get(cleaned.lower(), cleaned)


def parse_api_keys(raw: str | Sequence[str] | None) -> list[str]:
    """Parse a single key, comma-separated key string, or sequence into clean keys."""
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = []
        for item in raw:
            parts.extend(str(item).split(","))
    keys: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = part.strip().strip('"').strip("'")
        if cleaned and cleaned not in seen:
            keys.append(cleaned)
            seen.add(cleaned)
    return keys


def resolve_api_keys(
    provider: str,
    *,
    api_key: str | Sequence[str] | None = None,
    api_key_env: str | None = None,
    env_path: str | Path = ".env",
) -> list[str]:
    """Resolve one or more API keys for a provider.

    Resolution order:
      1. Explicit ``api_key`` argument (single string, comma-separated, or list).
      2. Custom ``api_key_env`` environment variable / ``.env`` entry.
      3. Provider default environment variable(s) / ``.env`` entries
         (``GROQ_API_KEY`` for groq; ``GEMINI_API_KEY`` then ``GOOGLE_API_KEY``
         for gemini).
    """
    explicit = parse_api_keys(api_key)
    if explicit:
        return explicit

    candidate_envs: list[str] = []
    if api_key_env:
        candidate_envs.append(api_key_env.strip())
    else:
        provider_key = provider.strip().lower()
        if provider_key not in PROVIDER_DEFAULT_ENV_VARS:
            raise ValueError(
                f"Unsupported provider '{provider}'. Choose from: "
                f"{', '.join(sorted(PROVIDER_DEFAULT_ENV_VARS))}."
            )
        candidate_envs.extend(PROVIDER_DEFAULT_ENV_VARS[provider_key])

    for env_name in candidate_envs:
        val = load_env_key(env_name, env_path=env_path)
        keys = parse_api_keys(val)
        if keys:
            return keys

    return []


class APIKeyPool:
    """Manages one or more API keys with safe round-robin rotation on HTTP 429."""

    def __init__(self, keys: Sequence[str]) -> None:
        cleaned = parse_api_keys(keys)
        if not cleaned:
            raise ValueError("APIKeyPool requires at least one non-empty API key.")
        self._keys: tuple[str, ...] = tuple(cleaned)
        self._index: int = 0

    @property
    def size(self) -> int:
        return len(self._keys)

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def current_key(self) -> str:
        return self._keys[self._index]

    def rotate(self) -> bool:
        """Advance to the next key if multiple keys exist. Returns True if rotated."""
        if len(self._keys) <= 1:
            return False
        self._index = (self._index + 1) % len(self._keys)
        return True


def detect_query_script(query: str) -> str:
    """Detect whether a query is 'devanagari', 'romanized', or 'english'."""
    stripped = query.strip()
    if not stripped:
        return "english"
    if has_devanagari_script(stripped):
        return "devanagari"
    tokens = re.findall(r"[a-z]+", stripped.lower())
    if not tokens:
        return "english"
    nepali_hits = sum(1 for tok in tokens if tok in _ROMANIZED_NEPALI_MARKERS)
    if nepali_hits >= 2 or (nepali_hits >= 1 and len(tokens) <= 5):
        return "romanized"
    return "english"


def resolve_response_language(
    detected_script: str,
    *,
    response_language: str = "auto",
    romanized_response_language: str = "english",
) -> str:
    """Determine target answer language ('nepali', 'english', or 'romanized')."""
    mode = response_language.strip().lower()
    if mode in ("nepali", "english", "romanized"):
        return mode
    if mode != "auto":
        raise ValueError(
            f"Invalid response_language '{response_language}'. "
            "Expected 'auto', 'nepali', 'english', or 'romanized'."
        )
    if detected_script == "devanagari":
        return "nepali"
    if detected_script == "romanized":
        rom_lang = romanized_response_language.strip().lower()
        if rom_lang not in ("nepali", "english", "romanized"):
            raise ValueError(
                f"Invalid romanized_response_language '{romanized_response_language}'. "
                "Expected 'english', 'nepali', or 'romanized'."
            )
        return rom_lang
    return "english"


def build_system_prompt(response_language: str) -> str:
    """Build the strict grounded RAG system prompt with JSON schema instructions."""
    if response_language == "nepali":
        lang_instruction = (
            "Write the 'answer' field in clear, natural Nepali (Devanagari script). "
            f"If the answer is not in the provided chunks, set 'answer' to: \"{DEFAULT_REFUSAL_NE}\""
        )
    elif response_language == "romanized":
        lang_instruction = (
            "Write the 'answer' field in clear, casual Romanized Nepali (ASCII Latin script). "
            f"If the answer is not in the provided chunks, set 'answer' to: \"{DEFAULT_REFUSAL_EN}\""
        )
    else:
        lang_instruction = (
            "Write the 'answer' field in clear, concise English. "
            f"If the answer is not in the provided chunks, set 'answer' to: \"{DEFAULT_REFUSAL_EN}\""
        )

    return (
        "You are a strict, citation-grounded Nepali financial regulation assistant "
        "covering Nepal Rastra Bank (NRB), SEBON, NEPSE, and CDSC documents.\n\n"
        "MANDATORY RULES:\n"
        "1. Answer ONLY using facts explicitly stated in the provided context chunks. "
        "NEVER use outside knowledge, assumptions, or extrapolated numbers.\n"
        "2. Preserve exact percentages, amounts (Rs./NPR), ratios, dates, fiscal years, "
        "and section/clause numbers from the chunks.\n"
        "3. Cite every factual claim inline using the exact chunk_id in square brackets, "
        "for example: [nrb_mp_2082_83_ne_c018]. ONLY cite chunk_ids that appear in the "
        "provided context.\n"
        "4. If the provided chunks do NOT contain enough information to answer the "
        "question (for example, live daily exchange rates, stock prices, or topics not "
        "covered in the chunks), you MUST refuse: set \"is_answerable\": false, "
        "\"citations\": [], and state that the information is not found in the provided "
        "regulatory documents.\n"
        f"5. {lang_instruction}\n"
        "6. Output ONLY a single valid JSON object matching this exact schema (no markdown, "
        "no code fences, no extra prose):\n"
        "{\n"
        '  "answer": "Grounded answer with inline [chunk_id] citations, or refusal message.",\n'
        '  "citations": ["chunk_id_1", "chunk_id_2"],\n'
        '  "is_answerable": true,\n'
        '  "confidence": "high" | "medium" | "low"\n'
        "}"
    )


def format_context_chunks(chunks: Sequence[ContextChunk]) -> str:
    """Format retrieved chunks into an unambiguous, citation-tagged prompt block."""
    if not chunks:
        return "[NO CONTEXT CHUNKS PROVIDED]"
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        meta_parts: list[str] = [f"chunk_id={ch.chunk_id}"]
        if ch.source:
            meta_parts.append(f"source={ch.source}")
        if ch.doc_id:
            meta_parts.append(f"doc_id={ch.doc_id}")
        if ch.page is not None:
            meta_parts.append(f"page={ch.page}")
        if ch.section:
            meta_parts.append(f"section={ch.section}")
        header = f"--- CHUNK {idx} ({', '.join(meta_parts)}) ---"
        blocks.append(f"{header}\n{ch.text.strip()}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, chunks: Sequence[ContextChunk]) -> str:
    """Construct the user prompt combining regulatory context chunks and the question."""
    context_block = format_context_chunks(chunks)
    return (
        f"CONTEXT CHUNKS:\n{context_block}\n\n"
        f"QUESTION:\n{query.strip()}\n\n"
        "Remember: return ONLY valid JSON with keys 'answer', 'citations', "
        "'is_answerable', and 'confidence'."
    )


def build_streaming_system_prompt(response_language: str) -> str:
    """Build a grounded system prompt for plain-text token streaming with inline citations."""
    if response_language == "nepali":
        lang_instruction = (
            "Write the answer in clear, natural Nepali (Devanagari script). "
            f"If the answer is not in the provided chunks, respond ONLY with: \"{DEFAULT_REFUSAL_NE}\""
        )
    elif response_language == "romanized":
        lang_instruction = (
            "Write the answer in clear, casual Romanized Nepali (ASCII Latin script). "
            f"If the answer is not in the provided chunks, respond ONLY with: \"{DEFAULT_REFUSAL_EN}\""
        )
    else:
        lang_instruction = (
            "Write the answer in clear, concise English. "
            f"If the answer is not in the provided chunks, respond ONLY with: \"{DEFAULT_REFUSAL_EN}\""
        )

    return (
        "You are a strict, citation-grounded Nepali financial regulation assistant "
        "covering Nepal Rastra Bank (NRB), SEBON, NEPSE, and CDSC documents.\n\n"
        "MANDATORY RULES:\n"
        "1. Answer ONLY using facts explicitly stated in the provided context chunks. "
        "NEVER use outside knowledge, assumptions, or extrapolated numbers.\n"
        "2. Preserve exact percentages, amounts (Rs./NPR), ratios, dates, fiscal years, "
        "and section/clause numbers from the chunks.\n"
        "3. Cite every factual claim inline using the exact chunk_id in square brackets, "
        "for example: [nrb_mp_2082_83_ne_c018]. ONLY cite chunk_ids that appear in the "
        "provided context.\n"
        "4. If the provided chunks do NOT contain enough information to answer the "
        "question (for example, live daily exchange rates, stock prices, or topics not "
        "covered in the chunks), you MUST refuse and state that the information is not "
        "found in the provided regulatory documents.\n"
        f"5. {lang_instruction}\n"
        "6. Output ONLY the grounded answer text directly (no JSON wrapper, no markdown "
        "code fences, no preamble)."
    )


def build_streaming_user_prompt(query: str, chunks: Sequence[ContextChunk]) -> str:
    """Construct the user prompt for token-streamed grounded generation."""
    context_block = format_context_chunks(chunks)
    return (
        f"CONTEXT CHUNKS:\n{context_block}\n\n"
        f"QUESTION:\n{query.strip()}\n\n"
        "Answer strictly from the context chunks above with inline [chunk_id] citations."
    )


def _strip_json_wrappers(raw_text: str) -> str:
    """Strip <think> tags and markdown code fences around JSON output."""
    text = _THINK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    # If the model wrapped JSON in stray prose, try locating the outermost {...}
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return text


def parse_and_validate_rag_json(raw_text: str) -> GroundedAnswer:
    """Parse raw LLM text and strictly validate it against the GroundedAnswer schema."""
    cleaned = _strip_json_wrappers(raw_text)
    try:
        data = json.loads(cleaned, strict=False)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(
            f"LLM output is not valid JSON: {exc}. Raw snippet: {raw_text[:300]!r}"
        ) from exc

    if not isinstance(data, dict):
        raise SchemaValidationError(
            f"Expected top-level JSON object, got {type(data).__name__}."
        )

    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise SchemaValidationError("Field 'answer' must be a non-empty string.")

    is_answerable = data.get("is_answerable")
    if not isinstance(is_answerable, bool):
        raise SchemaValidationError(
            f"Field 'is_answerable' must be a boolean, got {type(is_answerable).__name__}."
        )

    raw_citations = data.get("citations")
    if not isinstance(raw_citations, list):
        raise SchemaValidationError(
            f"Field 'citations' must be a list of strings, got {type(raw_citations).__name__}."
        )
    citations: list[str] = []
    seen: set[str] = set()
    for item in raw_citations:
        if not isinstance(item, str):
            raise SchemaValidationError(
                f"Every item in 'citations' must be a string, got {type(item).__name__}."
            )
        cid = item.strip().strip("[]").strip()
        if cid and cid not in seen:
            citations.append(cid)
            seen.add(cid)

    confidence_raw = data.get("confidence", "medium")
    confidence = str(confidence_raw).strip().lower() if confidence_raw is not None else "medium"
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"

    return GroundedAnswer(
        answer=answer.strip(),
        citations=tuple(citations),
        is_answerable=is_answerable,
        confidence=confidence,
    )


def extract_inline_citations(
    answer: str,
    provided_chunk_ids: Sequence[str] = (),
) -> tuple[str, ...]:
    """Extract inline ``[chunk_id]`` citations from answer text in order of appearance."""
    provided_set = set(provided_chunk_ids)
    found: list[str] = []
    seen: set[str] = set()

    for match in _BRACKET_GROUP_RE.finditer(answer):
        inside = match.group(1).strip()
        # Support comma/semicolon-separated IDs inside one bracket pair
        parts = [p.strip() for p in re.split(r"[,;]", inside) if p.strip()]
        for part in parts:
            if part in provided_set or _CHUNK_ID_TOKEN_RE.fullmatch(part):
                if part not in seen:
                    found.append(part)
                    seen.add(part)
    return tuple(found)


def verify_citations(
    structured_citations: Sequence[str],
    inline_citations: Sequence[str],
    provided_chunk_ids: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Verify all cited chunk IDs against the retrieved context chunks.

    Returns:
        ``(verified_citations, hallucinated_citations)`` preserving first-seen order.
    """
    provided_set = set(provided_chunk_ids)
    verified: list[str] = []
    hallucinated: list[str] = []
    seen: set[str] = set()

    for cid in (*structured_citations, *inline_citations):
        if cid in seen:
            continue
        seen.add(cid)
        if cid in provided_set:
            verified.append(cid)
        else:
            hallucinated.append(cid)

    return tuple(verified), tuple(hallucinated)


def detect_refusal(answer: str, is_answerable: bool) -> bool:
    """Return True if the model refused to answer (via flag or refusal phrasing)."""
    if not is_answerable:
        return True
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def _default_requests_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, Mapping[str, str], dict[str, Any]]:
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    try:
        body = resp.json()
    except ValueError:
        body = {"error": {"message": resp.text[:500]}}
    return resp.status_code, resp.headers, body


def _default_requests_stream_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, Mapping[str, str], Iterator[str]]:
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s, stream=True)
    if resp.status_code != 200:
        err_text = resp.text[:500]
        resp.close()
        return resp.status_code, resp.headers, iter([err_text])

    def _iter_lines() -> Iterator[str]:
        try:
            for raw_line in resp.iter_lines(decode_unicode=False):
                if raw_line is not None:
                    yield raw_line.decode("utf-8", errors="replace")
        finally:
            resp.close()

    return resp.status_code, resp.headers, _iter_lines()


def _parse_retry_after(headers: Mapping[str, str], *, max_wait_s: float = 65.0) -> float | None:
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        val = max(float(raw), 0.1)
        return min(val, max_wait_s)
    except ValueError:
        return None


def _extract_error_message(body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err is not None:
            return str(err)
    return str(body)[:500]


class GroundedRAGPipeline:
    """Grounded generation pipeline supporting Groq and Google AI Studio (Gemini).

    Supports deterministic JSON generation (``temperature=0.0``), strict
    schema validation, inline & structured citation verification, exponential
    backoff on HTTP 429/5xx, and automatic multi-key rotation on HTTP 429.
    """

    def __init__(
        self,
        *,
        provider: str = "groq",
        model: str | None = None,
        api_key: str | Sequence[str] | None = None,
        api_key_env: str | None = None,
        env_path: str | Path = ".env",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_language: str = "auto",
        romanized_response_language: str = "english",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = 1.5,
        groq_url: str = GROQ_CHAT_COMPLETIONS_URL,
        vercel_url: str = VERCEL_AI_GATEWAY_URL,
        gemini_base_url: str = GEMINI_API_BASE_URL,
        transport: TransportFn | None = None,
        stream_transport: StreamTransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        normalized_provider = provider.strip().lower()
        if normalized_provider not in ("groq", "gemini", "vercel"):
            raise ValueError(
                f"Unsupported provider '{provider}'. Expected 'groq', 'gemini', or 'vercel'."
            )

        self.provider = normalized_provider
        default_models = {
            "groq": DEFAULT_GROQ_MODEL,
            "gemini": DEFAULT_GEMINI_MODEL,
            "vercel": DEFAULT_VERCEL_MODEL,
        }
        self.model = resolve_model_name(model or default_models[normalized_provider])

        resolved_keys = resolve_api_keys(
            normalized_provider,
            api_key=api_key,
            api_key_env=api_key_env,
            env_path=env_path,
        )
        if not resolved_keys:
            if transport is None and stream_transport is None:
                expected_vars = api_key_env or " or ".join(
                    PROVIDER_DEFAULT_ENV_VARS[normalized_provider]
                )
                raise ValueError(
                    f"No API key found for provider '{normalized_provider}'. "
                    f"Set {expected_vars} in your environment or {env_path}, "
                    "or pass api_key explicitly."
                )
            resolved_keys = ["test-key"]

        self._key_pool = APIKeyPool(resolved_keys)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.response_language = response_language
        self.romanized_response_language = romanized_response_language
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.groq_url = groq_url
        self.vercel_url = vercel_url
        self.gemini_base_url = gemini_base_url.rstrip("/")
        self._transport = transport or _default_requests_transport
        self._stream_transport = stream_transport or _default_requests_stream_transport
        self._sleep = sleep_fn

    @property
    def num_api_keys(self) -> int:
        return self._key_pool.size

    def _build_request(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
        *,
        enforce_json_mode: bool = True,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider in ("groq", "vercel"):
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if enforce_json_mode:
                payload["response_format"] = {"type": "json_object"}
            endpoint = self.groq_url if self.provider == "groq" else self.vercel_url
            return endpoint, headers, payload

        # Google AI Studio (Gemini REST API)
        url = f"{self.gemini_base_url}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        return url, headers, payload

    def _parse_provider_response(
        self, body: dict[str, Any]
    ) -> tuple[str, int, int, int]:
        if self.provider in ("groq", "vercel"):
            choices = body.get("choices") or []
            if not choices:
                raise GenerationError(f"{self.provider} response missing 'choices': {body}")
            raw_content = choices[0].get("message", {}).get("content", "")
            usage = body.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            t_tok = int(usage.get("total_tokens", p_tok + c_tok))
            return str(raw_content), p_tok, c_tok, t_tok

        # Gemini response
        candidates = body.get("candidates") or []
        if not candidates:
            raise GenerationError(f"Gemini response missing 'candidates': {body}")
        parts = candidates[0].get("content", {}).get("parts") or []
        raw_content = "".join(str(p.get("text", "")) for p in parts)
        usage = body.get("usageMetadata") or {}
        p_tok = int(usage.get("promptTokenCount", 0))
        c_tok = int(usage.get("candidatesTokenCount", 0))
        t_tok = int(usage.get("totalTokenCount", p_tok + c_tok))
        return raw_content, p_tok, c_tok, t_tok

    def _call_llm(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, int, int, int, int, int]:
        """Call the configured LLM with rate-limit backoff and multi-key rotation.

        Returns:
            ``(raw_text, prompt_tokens, completion_tokens, total_tokens, attempts, key_index)``
        """
        last_err: Exception | None = None
        enforce_json_mode = True
        for attempt in range(self.max_retries + 1):
            key_idx = self._key_pool.current_index
            url, headers, payload = self._build_request(
                system_prompt,
                user_prompt,
                self._key_pool.current_key,
                enforce_json_mode=enforce_json_mode,
            )
            try:
                status, resp_headers, body = self._transport(
                    url, headers, payload, self.timeout_s
                )
            except requests.RequestException as exc:
                last_err = GenerationError(
                    f"{self.provider} network error on attempt {attempt + 1}: {exc}"
                )
                if attempt < self.max_retries:
                    self._sleep(self.backoff_base_s * (2**attempt))
                    continue
                raise last_err from exc

            if status == 200:
                raw_text, p_tok, c_tok, t_tok = self._parse_provider_response(body)
                return raw_text, p_tok, c_tok, t_tok, attempt + 1, key_idx

            err_msg = _extract_error_message(body)

            if status == 429:
                last_err = RateLimitError(
                    f"{self.provider} rate limit (HTTP 429, key #{key_idx}): {err_msg}"
                )
                if attempt < self.max_retries:
                    rotated = self._key_pool.rotate()
                    # Fast-switch across keys on the first pass; once all keys
                    # have been tried in this call, back off so RPM windows reset.
                    if rotated and attempt < self._key_pool.size - 1:
                        self._sleep(0.2)
                    else:
                        retry_after = _parse_retry_after(resp_headers)
                        delay = (
                            retry_after
                            if retry_after is not None
                            else self.backoff_base_s * (2**attempt)
                        )
                        self._sleep(delay)
                    continue
                raise last_err

            if status in (500, 502, 503, 504):
                last_err = GenerationError(
                    f"{self.provider} server error (HTTP {status}): {err_msg}"
                )
                if attempt < self.max_retries:
                    retry_after = _parse_retry_after(resp_headers)
                    delay = (
                        retry_after
                        if retry_after is not None
                        else self.backoff_base_s * (2**attempt)
                    )
                    self._sleep(delay)
                    continue
                raise last_err

            if (
                status == 400
                and self.provider in ("groq", "vercel")
                and enforce_json_mode
                and ("json" in err_msg.lower() or "response_format" in err_msg.lower())
                and attempt < self.max_retries
            ):
                enforce_json_mode = False
                continue

            if status == 413:
                raise RequestTooLargeError(f"{self.provider} HTTP 413: {err_msg}")

            raise GenerationError(
                f"{self.provider} HTTP {status}: {err_msg}"
            )

        raise last_err or GenerationError(f"{self.provider} request failed unexpectedly.")

    def generate(
        self,
        query: str,
        chunks: Sequence[ContextChunk | Mapping[str, Any] | Any],
        *,
        query_script: str | None = None,
        response_language: str | None = None,
        raise_on_error: bool = False,
    ) -> GenerationResult:
        """Generate a grounded, citation-verified answer for a query and retrieved chunks.

        Args:
            query: User question in Devanagari, Romanized Nepali, or English.
            chunks: Retrieved regulatory chunks (``ContextChunk``, ``RetrievedChunk``, or dict).
            query_script: Optional explicit script label (``devanagari``/``romanized``/``english``).
            response_language: Optional override for answer language.
            raise_on_error: If True, re-raise API/schema errors instead of capturing in ``error``.
        """
        context_chunks = tuple(ContextChunk.from_obj(c) for c in chunks)
        provided_ids = tuple(c.chunk_id for c in context_chunks)

        detected = (
            query_script.strip().lower()
            if query_script
            else detect_query_script(query)
        )
        target_lang = resolve_response_language(
            detected,
            response_language=response_language or self.response_language,
            romanized_response_language=self.romanized_response_language,
        )

        # Short-circuit cleanly when no chunks are provided
        if not context_chunks:
            refusal_msg = (
                DEFAULT_REFUSAL_NE if target_lang == "nepali" else DEFAULT_REFUSAL_EN
            )
            return GenerationResult(
                query=query,
                detected_script=detected,
                response_language=target_lang,
                provider=self.provider,
                model=self.model,
                answer=refusal_msg,
                is_answerable=False,
                is_refusal=True,
                citations=(),
                inline_citations=(),
                verified_citations=(),
                hallucinated_citations=(),
                retrieved_chunk_ids=(),
                confidence="high",
                latency_ms=0.0,
                attempts=0,
            )

        system_prompt = build_system_prompt(target_lang)

        t0 = time.perf_counter()
        raw_text = ""
        p_tok = c_tok = t_tok = 0
        attempts = 0
        key_idx = self._key_pool.current_index
        active_chunks = context_chunks

        try:
            while True:
                user_prompt = build_user_prompt(query, active_chunks)
                try:
                    raw_text, p_tok, c_tok, t_tok, call_attempts, key_idx = self._call_llm(
                        system_prompt, user_prompt
                    )
                    attempts += call_attempts
                    break
                except RequestTooLargeError:
                    attempts += 1
                    if len(active_chunks) <= 1:
                        raise
                    # Drop the lowest-ranked chunk and retry under provider's token cap
                    active_chunks = active_chunks[:-1]

            active_ids = tuple(c.chunk_id for c in active_chunks)
            parsed = parse_and_validate_rag_json(raw_text)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            inline_cites = extract_inline_citations(parsed.answer, active_ids)
            verified_cites, hallucinated_cites = verify_citations(
                parsed.citations, inline_cites, active_ids
            )
            is_refusal = detect_refusal(parsed.answer, parsed.is_answerable)

            return GenerationResult(
                query=query,
                detected_script=detected,
                response_language=target_lang,
                provider=self.provider,
                model=self.model,
                answer=parsed.answer,
                is_answerable=parsed.is_answerable and not is_refusal,
                is_refusal=is_refusal,
                citations=parsed.citations,
                inline_citations=inline_cites,
                verified_citations=verified_cites,
                hallucinated_citations=hallucinated_cites,
                retrieved_chunk_ids=active_ids,
                confidence=parsed.confidence,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                latency_ms=latency_ms,
                attempts=attempts,
                api_key_index=key_idx,
                raw_response=raw_text,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if raise_on_error:
                raise
            return GenerationResult(
                query=query,
                detected_script=detected,
                response_language=target_lang,
                provider=self.provider,
                model=self.model,
                answer="",
                is_answerable=False,
                is_refusal=False,
                citations=(),
                inline_citations=(),
                verified_citations=(),
                hallucinated_citations=(),
                retrieved_chunk_ids=provided_ids,
                confidence="low",
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                latency_ms=latency_ms,
                attempts=attempts or 1,
                api_key_index=key_idx,
                raw_response=raw_text,
                error=str(exc),
            )

    def _build_stream_request(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider in ("groq", "vercel"):
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": True,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            endpoint = self.groq_url if self.provider == "groq" else self.vercel_url
            return endpoint, headers, payload

        # Google AI Studio (Gemini SSE streaming REST API)
        url = f"{self.gemini_base_url}/{self.model}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        return url, headers, payload

    def _parse_stream_sse_event(
        self, data_str: str
    ) -> tuple[str, tuple[int, int, int] | None]:
        """Extract (text_delta, optional (prompt, completion, total) usage) from SSE JSON."""
        if not data_str or data_str == "[DONE]":
            return "", None
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            return "", None

        if self.provider in ("groq", "vercel"):
            choices = obj.get("choices") or []
            delta_text = ""
            if choices:
                delta = choices[0].get("delta") or {}
                delta_text = str(delta.get("content") or "")
            usage = obj.get("usage") or (
                obj.get("x_groq", {}).get("usage")
                if isinstance(obj.get("x_groq"), dict)
                else None
            )
            usage_tuple = None
            if isinstance(usage, dict) and usage:
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                t_tok = int(usage.get("total_tokens", p_tok + c_tok))
                usage_tuple = (p_tok, c_tok, t_tok)
            return delta_text, usage_tuple

        # Gemini SSE event
        candidates = obj.get("candidates") or []
        delta_text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts") or []
            delta_text = "".join(str(p.get("text", "")) for p in parts)
        usage = obj.get("usageMetadata")
        usage_tuple = None
        if isinstance(usage, dict) and usage:
            p_tok = int(usage.get("promptTokenCount", 0))
            c_tok = int(usage.get("candidatesTokenCount", 0))
            t_tok = int(usage.get("totalTokenCount", p_tok + c_tok))
            usage_tuple = (p_tok, c_tok, t_tok)
        return delta_text, usage_tuple

    def generate_stream(
        self,
        query: str,
        chunks: Sequence[ContextChunk | Mapping[str, Any] | Any],
        *,
        query_script: str | None = None,
        response_language: str | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Stream grounded answer tokens and finish with a verified GenerationResult.

        Yields tuples of:
          - ``("token", str)`` for each incremental text delta as it arrives.
          - ``("result", GenerationResult)`` once the stream completes (or fails),
            containing code-verified citations, refusal flags, and latency/token stats.
        """
        context_chunks = tuple(ContextChunk.from_obj(c) for c in chunks)
        provided_ids = tuple(c.chunk_id for c in context_chunks)

        detected = (
            query_script.strip().lower()
            if query_script
            else detect_query_script(query)
        )
        target_lang = resolve_response_language(
            detected,
            response_language=response_language or self.response_language,
            romanized_response_language=self.romanized_response_language,
        )

        if not context_chunks:
            refusal_msg = (
                DEFAULT_REFUSAL_NE if target_lang == "nepali" else DEFAULT_REFUSAL_EN
            )
            yield ("token", refusal_msg)
            yield (
                "result",
                GenerationResult(
                    query=query,
                    detected_script=detected,
                    response_language=target_lang,
                    provider=self.provider,
                    model=self.model,
                    answer=refusal_msg,
                    is_answerable=False,
                    is_refusal=True,
                    citations=(),
                    inline_citations=(),
                    verified_citations=(),
                    hallucinated_citations=(),
                    retrieved_chunk_ids=(),
                    confidence="high",
                    latency_ms=0.0,
                    attempts=0,
                ),
            )
            return

        system_prompt = build_streaming_system_prompt(target_lang)
        user_prompt = build_streaming_user_prompt(query, context_chunks)

        t0 = time.perf_counter()
        p_tok = c_tok = t_tok = 0
        key_idx = self._key_pool.current_index
        attempts = 0
        chunks_out: list[str] = []

        try:
            status = 0
            resp_headers: Mapping[str, str] = {}
            line_iter: Iterator[str] = iter(())
            last_err: Exception | None = None

            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                key_idx = self._key_pool.current_index
                url, headers, payload = self._build_stream_request(
                    system_prompt, user_prompt, self._key_pool.current_key
                )
                try:
                    status, resp_headers, line_iter = self._stream_transport(
                        url, headers, payload, self.timeout_s
                    )
                except requests.RequestException as exc:
                    last_err = GenerationError(
                        f"{self.provider} stream network error on attempt {attempts}: {exc}"
                    )
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_s * (2**attempt))
                        continue
                    raise last_err from exc

                if status == 200:
                    last_err = None
                    break

                err_snippet = " ".join(line_iter)[:500]
                if status == 429:
                    last_err = RateLimitError(
                        f"{self.provider} rate limit (HTTP 429, key #{key_idx}): {err_snippet}"
                    )
                    if attempt < self.max_retries:
                        rotated = self._key_pool.rotate()
                        if rotated and attempt < self._key_pool.size - 1:
                            self._sleep(0.2)
                        else:
                            retry_after = _parse_retry_after(resp_headers)
                            delay = (
                                retry_after
                                if retry_after is not None
                                else self.backoff_base_s * (2**attempt)
                            )
                            self._sleep(delay)
                        continue
                    raise last_err

                if status in (500, 502, 503, 504):
                    last_err = GenerationError(
                        f"{self.provider} server error (HTTP {status}): {err_snippet}"
                    )
                    if attempt < self.max_retries:
                        retry_after = _parse_retry_after(resp_headers)
                        delay = (
                            retry_after
                            if retry_after is not None
                            else self.backoff_base_s * (2**attempt)
                        )
                        self._sleep(delay)
                        continue
                    raise last_err

                raise GenerationError(
                    f"{self.provider} HTTP {status}: {err_snippet}"
                )

            if last_err is not None:
                raise last_err

            for raw_line in line_iter:
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    delta_text, usage_tuple = self._parse_stream_sse_event(data_str)
                    if usage_tuple is not None:
                        p_tok, c_tok, t_tok = usage_tuple
                    if delta_text:
                        chunks_out.append(delta_text)
                        yield ("token", delta_text)

            raw_text = "".join(chunks_out)
            cleaned_answer = _THINK_RE.sub("", raw_text).strip()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            inline_cites = extract_inline_citations(cleaned_answer, provided_ids)
            verified_cites, hallucinated_cites = verify_citations(
                inline_cites, inline_cites, provided_ids
            )
            is_refusal = detect_refusal(cleaned_answer, True)

            yield (
                "result",
                GenerationResult(
                    query=query,
                    detected_script=detected,
                    response_language=target_lang,
                    provider=self.provider,
                    model=self.model,
                    answer=cleaned_answer,
                    is_answerable=bool(cleaned_answer) and not is_refusal,
                    is_refusal=is_refusal,
                    citations=inline_cites,
                    inline_citations=inline_cites,
                    verified_citations=verified_cites,
                    hallucinated_citations=hallucinated_cites,
                    retrieved_chunk_ids=provided_ids,
                    confidence="high" if verified_cites and not hallucinated_cites else "medium",
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_ms=latency_ms,
                    attempts=attempts,
                    api_key_index=key_idx,
                    raw_response=raw_text,
                ),
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            yield (
                "result",
                GenerationResult(
                    query=query,
                    detected_script=detected,
                    response_language=target_lang,
                    provider=self.provider,
                    model=self.model,
                    answer="".join(chunks_out),
                    is_answerable=False,
                    is_refusal=False,
                    citations=(),
                    inline_citations=(),
                    verified_citations=(),
                    hallucinated_citations=(),
                    retrieved_chunk_ids=provided_ids,
                    confidence="low",
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_ms=latency_ms,
                    attempts=attempts or 1,
                    api_key_index=key_idx,
                    raw_response="".join(chunks_out),
                    error=str(exc),
                ),
            )
