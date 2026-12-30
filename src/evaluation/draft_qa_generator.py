"""Semi-automated candidate QA generator using Groq LLMs.

Samples diverse Nepali chunks across NRB, SEBON, and NEPSE, drafts schema-compliant
cross-script QA pairs (Devanagari, casual Romanized Nepali, English) grounded in
verbatim evidence quotes, validates every candidate against ``eval_schema.py``, and
supports resumable multi-model execution with rate-limit backoff.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

from src.evaluation.eval_schema import (
    DIFFICULTIES,
    IAST_DIACRITIC_RE,
    _adjacent_chunk_ids,
    load_chunks_index,
    normalize_ws,
    validate_item,
)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
)

ALLOWED_DRAFT_QTYPES = frozenset({"factual", "numerical", "policy_rule"})

# Minimal IAST -> casual ASCII fallback map for sanitizing stray diacritics in Romanized queries
_IAST_TO_ASCII = str.maketrans(
    {
        "ā": "a",
        "ī": "i",
        "ū": "u",
        "ṛ": "ri",
        "ṝ": "ri",
        "ḷ": "l",
        "ṃ": "m",
        "ḥ": "h",
        "ṅ": "n",
        "ñ": "n",
        "ṭ": "t",
        "ḍ": "d",
        "ṇ": "n",
        "ś": "sh",
        "ṣ": "sh",
        "Ā": "A",
        "Ī": "I",
        "Ū": "U",
        "Ṛ": "Ri",
        "Ṝ": "Ri",
        "Ḷ": "L",
        "Ṃ": "M",
        "Ḥ": "H",
        "Ṅ": "N",
        "Ñ": "N",
        "Ṭ": "T",
        "Ḍ": "D",
        "Ṇ": "N",
        "Ś": "Sh",
        "Ṣ": "Sh",
    }
)

SYSTEM_PROMPT = """You are a Nepali financial regulation dataset annotator helping draft candidate QA pairs for an academic cross-script RAG benchmark covering NRB, SEBON, and NEPSE documents.

Given a single Nepali regulatory text chunk, draft {num_questions} high-quality, self-contained question-answer pair(s) strictly grounded in that chunk.

Rules:
1. Every question MUST be answerable solely from the provided chunk text. Do NOT invent numbers, dates, or rules not in the text.
2. Each question must be concrete and self-contained (mention the relevant regulation/directive/topic when helpful so a reader knows what is being asked without seeing the chunk).
3. Provide THREE parallel query scripts:
   - query_devanagari: Natural Nepali in Devanagari Unicode.
   - query_romanized: Natural, casual ASCII Romanized Nepali as real Nepali investors/students type on phones/keyboards (e.g., "margin lending ko limit kati percent hunchha?", "broker le client ko order kun order ma entry garnu parcha?"). NEVER use academic IAST diacritics (no ā, ī, ū, ṭ, ḍ, ś, ṣ, ṇ) and NEVER include Devanagari characters. Must NOT be identical to query_english.
   - query_english: Clear, natural English version of the same question.
4. Provide:
   - question_type: one of "factual", "numerical", or "policy_rule" (prefer "numerical" whenever the answer hinges on a %, Rs. amount, days, tenure, ratio, or threshold).
   - difficulty: one of "easy", "medium", or "hard".
   - code_mixed_romanized: true if query_romanized mixes English financial terms (e.g., "margin lending", "broker", "IPO", "policy rate", "T+2") with Nepali grammar; false if mostly Nepali words.
   - evidence_quote: an EXACT verbatim substring copied character-for-character from the chunk text (20 to 400 characters) that directly supports the answer. Do NOT paraphrase or alter punctuation.
   - gold_answer: concise, accurate English answer (1-3 sentences, grounded strictly in the chunk).
   - gold_answer_ne: concise, accurate Nepali Devanagari answer (1-3 sentences, grounded strictly in the chunk).
   - key_facts: list of 1 to 4 short factual bullet strings (in English) capturing the essential facts/numbers.

Return ONLY valid JSON with this exact top-level structure:
{{
  "items": [
    {{
      "query_devanagari": "...",
      "query_romanized": "...",
      "query_english": "...",
      "question_type": "factual|numerical|policy_rule",
      "difficulty": "easy|medium|hard",
      "code_mixed_romanized": true,
      "evidence_quote": "EXACT verbatim substring from the chunk",
      "gold_answer": "...",
      "gold_answer_ne": "...",
      "key_facts": ["...", "..."]
    }}
  ]
}}"""


def load_env_file(env_path: Path = Path(".env")) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a .env file without external dependencies."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
    return loaded


def resolve_groq_api_key(env_path: Path = Path(".env")) -> str:
    """Resolve GROQ_API_KEY from environment or .env file."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    env_vars = load_env_file(env_path)
    key = env_vars.get("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY not found in environment or .env file. "
            "Set GROQ_API_KEY before running draft QA generation."
        )
    return key


def load_existing_eval_state(
    paths: list[Path],
) -> tuple[set[str], int, set[str], set[str], set[str]]:
    """Inspect existing eval JSONL files to avoid duplicate chunks, queries, or qids.

    Returns:
        (covered_chunk_ids, max_qid_num, seen_eng, seen_rom, seen_dev)
    """
    covered_chunks: set[str] = set()
    max_qid = 0
    seen_eng: set[str] = set()
    seen_rom: set[str] = set()
    seen_dev: set[str] = set()

    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                qid = item.get("qid", "")
                m = re.match(r"^q_([0-9]+)$", str(qid))
                if m:
                    max_qid = max(max_qid, int(m.group(1)))
                for cid in item.get("gold_chunk_ids", []):
                    covered_chunks.add(cid)
                for field_name, seen_set in [
                    ("query_english", seen_eng),
                    ("query_romanized", seen_rom),
                    ("query_devanagari", seen_dev),
                ]:
                    val = item.get(field_name)
                    if isinstance(val, str) and val.strip():
                        seen_set.add(normalize_ws(val).lower())
    return covered_chunks, max_qid, seen_eng, seen_rom, seen_dev


def sample_diverse_chunks(
    chunks_index: dict[str, dict[str, Any]],
    *,
    target_total: int = 165,
    source_quotas: dict[str, int] | None = None,
    exclude_chunk_ids: set[str] | None = None,
    min_words: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stratified sampler across NRB, SEBON, and NEPSE Nepali-only chunks.

    - Enforces ``language == 'ne'`` (no English document leakage).
    - Spreads samples across all documents in each authority rather than letting
      one huge document (like ``nrb_ud_abc_2082_ne``) dominate.
    - Within each document, picks chunks spaced across the document to maximize
      section diversity.
    """
    rng = random.Random(seed)
    excluded = exclude_chunk_ids or set()

    if source_quotas is None:
        # Balanced ~40% NRB, ~36% SEBON, ~24% NEPSE
        nrb_q = round(target_total * 0.40)
        sebon_q = round(target_total * 0.36)
        nepse_q = max(0, target_total - nrb_q - sebon_q)
        source_quotas = {"NRB": nrb_q, "SEBON": sebon_q, "NEPSE": nepse_q}

    by_source_doc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for chunk in chunks_index.values():
        if chunk.get("language") != "ne":
            continue
        if chunk["chunk_id"] in excluded:
            continue
        if int(chunk.get("word_count", 0)) < min_words:
            continue
        by_source_doc[chunk["source"]][chunk["doc_id"]].append(chunk)

    # Sort each doc's chunks deterministically by chunk_id
    for src_docs in by_source_doc.values():
        for doc_id in src_docs:
            src_docs[doc_id].sort(key=lambda c: c["chunk_id"])

    selected: list[dict[str, Any]] = []

    for source in ("NRB", "SEBON", "NEPSE"):
        quota = source_quotas.get(source, 0)
        docs_map = by_source_doc.get(source, {})
        if quota <= 0 or not docs_map:
            continue

        doc_ids = sorted(docs_map.keys())
        # Allocate per-doc quotas using round-robin + proportional floor so every doc is represented
        per_doc_quota: dict[str, int] = {d: 0 for d in doc_ids}
        remaining = quota

        # Pass 1: give every document up to 3 chunks (or all it has) for broad coverage
        for _ in range(3):
            for d in doc_ids:
                if remaining <= 0:
                    break
                if per_doc_quota[d] < len(docs_map[d]):
                    per_doc_quota[d] += 1
                    remaining -= 1

        # Pass 2: distribute remaining quota proportionally to remaining capacity,
        # capped per doc so no single huge doc takes >45% of its source quota
        max_per_doc = max(4, int(quota * 0.45))
        while remaining > 0:
            progressed = False
            # Prefer docs with more remaining chunks (deterministic tie-break)
            candidates = sorted(
                doc_ids,
                key=lambda d: (-(len(docs_map[d]) - per_doc_quota[d]), d),
            )
            for d in candidates:
                if remaining <= 0:
                    break
                cap = min(len(docs_map[d]), max_per_doc)
                if per_doc_quota[d] < cap:
                    per_doc_quota[d] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                # Relax cap if needed to fill quota
                for d in candidates:
                    if remaining <= 0:
                        break
                    if per_doc_quota[d] < len(docs_map[d]):
                        per_doc_quota[d] += 1
                        remaining -= 1
                        progressed = True
            if not progressed:
                break

        # Sample spaced positions within each document
        for d in doc_ids:
            k = per_doc_quota[d]
            if k <= 0:
                continue
            pool = docs_map[d]
            if k >= len(pool):
                chosen = list(pool)
            else:
                # Divide pool into k strata and pick 1 random chunk from each stratum
                chosen = []
                step = len(pool) / k
                for i in range(k):
                    lo = int(i * step)
                    hi = max(lo + 1, int((i + 1) * step))
                    chosen.append(pool[rng.randrange(lo, min(hi, len(pool)))])
            selected.extend(chosen)

    # Interleave across sources/docs so partial runs stay balanced
    rng.shuffle(selected)
    return selected


def sanitize_romanized(text: str) -> str:
    """Remove accidental IAST diacritics and normalize whitespace."""
    cleaned = text.translate(_IAST_TO_ASCII)
    # Also strip any residual combining diacritical marks
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKD", cleaned) if not unicodedata.combining(ch)
    )
    return normalize_ws(cleaned)


def recover_verbatim_quote(quote: str, chunk_text: str) -> str | None:
    """Verify or conservatively recover a verbatim substring from chunk_text.

    Returns a quote guaranteed to satisfy ``normalize_ws(q) in normalize_ws(chunk_text)``,
    or None if no reliable verbatim match (>= 15 chars) is found.
    """
    if not quote or not chunk_text:
        return None
    norm_chunk = normalize_ws(chunk_text)
    norm_quote = normalize_ws(quote)
    if len(norm_quote) >= 10 and norm_quote in norm_chunk:
        return norm_quote[:1000]

    # Try stripping leading/trailing quotes or ellipses added by LLMs
    trimmed = norm_quote.strip(" \"'“”‘’।.,;:-…")
    if len(trimmed) >= 15 and trimmed in norm_chunk:
        return trimmed[:1000]

    # Try splitting on sentence/clause delimiters and finding the longest verbatim span
    segments = [
        s.strip(" \"'“”‘’…")
        for s in re.split(r"[।.?!\n]+|(?:\.\.\.)", trimmed)
        if len(s.strip()) >= 15
    ]
    for seg in sorted(segments, key=len, reverse=True):
        if seg in norm_chunk:
            return seg[:1000]

    # Sliding word-window fallback: find longest contiguous >=5-word window in chunk
    words = trimmed.split()
    if len(words) >= 5:
        for win in range(min(len(words), 25), 4, -1):
            for start in range(0, len(words) - win + 1):
                cand = " ".join(words[start : start + win])
                if len(cand) >= 20 and cand in norm_chunk:
                    return cand[:1000]

    return None


def find_overlap_neighbors(
    chunk_id: str,
    quote: str,
    chunks_index: dict[str, dict[str, Any]],
) -> list[str]:
    """Find adjacent chunks (c_{i-1}, c_{i+1}) that also contain the verbatim quote."""
    norm_quote = normalize_ws(quote)
    neighbors: list[str] = []
    for nb_cid in _adjacent_chunk_ids(chunk_id):
        nb = chunks_index.get(nb_cid)
        if nb and nb.get("language") == "ne":
            if norm_quote in normalize_ws(nb["text"]):
                neighbors.append(nb_cid)
    return neighbors


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from LLM response, tolerating markdown fences or preamble."""
    text = raw_text.strip()
    # Strip <think>...</think> blocks if any model emits them inline
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not extract JSON object from model output: {text[:200]!r}")


def build_schema_item(
    raw_cand: dict[str, Any],
    chunk: dict[str, Any],
    *,
    qid: str,
    draft_model: str,
    chunks_index: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Convert a raw LLM draft candidate into a strictly validated eval_schema item."""
    cid = chunk["chunk_id"]
    quote = recover_verbatim_quote(str(raw_cand.get("evidence_quote", "")), chunk["text"])
    if quote is None:
        return None, [f"[{qid}] Could not ground evidence_quote verbatim in {cid}"]

    q_dev = unicodedata.normalize("NFC", normalize_ws(str(raw_cand.get("query_devanagari", ""))))
    q_rom = sanitize_romanized(str(raw_cand.get("query_romanized", "")))
    q_eng = normalize_ws(str(raw_cand.get("query_english", "")))
    ans_en = normalize_ws(str(raw_cand.get("gold_answer", "")))
    ans_ne = unicodedata.normalize("NFC", normalize_ws(str(raw_cand.get("gold_answer_ne", ""))))

    q_type = str(raw_cand.get("question_type", "factual")).strip().lower()
    if q_type not in ALLOWED_DRAFT_QTYPES:
        q_type = "factual"

    difficulty = str(raw_cand.get("difficulty", "medium")).strip().lower()
    if difficulty not in DIFFICULTIES:
        difficulty = "medium"

    code_mixed = bool(raw_cand.get("code_mixed_romanized", True))

    raw_kf = raw_cand.get("key_facts", [])
    key_facts: list[str] = []
    if isinstance(raw_kf, list):
        for kf in raw_kf:
            s = normalize_ws(str(kf))
            if 1 <= len(s) <= 160:
                key_facts.append(s)
            if len(key_facts) >= 6:
                break
    if not key_facts and ans_en:
        key_facts = [ans_en[:155]]

    acceptable_ids = find_overlap_neighbors(cid, quote, chunks_index)

    section_preview = normalize_ws(str(chunk.get("section", "")))[:60]
    notes = (
        f"LLM draft from {chunk['doc_id']} (p.{chunk.get('page', '?')}, "
        f"sec: {section_preview}). Needs human verification."
    )[:500]

    item: dict[str, Any] = {
        "qid": qid,
        "query_devanagari": q_dev,
        "query_romanized": q_rom,
        "query_romanized_variants": [],
        "query_english": q_eng,
        "question_type": q_type,
        "evidence_mode": "single",
        "gold_chunk_ids": [cid],
        "acceptable_chunk_ids": acceptable_ids,
        "gold_evidence_quotes": [{"chunk_id": cid, "quote": quote}],
        "gold_answer": ans_en,
        "gold_answer_ne": ans_ne,
        "key_facts": key_facts,
        "source_authority": chunk["source"],
        "target_doc_ids": [chunk["doc_id"]],
        "difficulty": difficulty,
        "unanswerable_reason": None,
        "code_mixed_romanized": code_mixed,
        "creation_method": "llm_draft_human_verified",
        "draft_model": draft_model,
        "verified_by_human": False,
        "peer_verifications": [],
        "notes": notes,
    }

    errors, _warnings = validate_item(item, chunks_index, require_verified=False)
    if errors:
        return None, errors
    return item, []


def _parse_reset_seconds(header_val: str | None) -> float:
    """Parse Groq rate-limit reset duration strings like '2.16s' or '1m26.4s'."""
    if not header_val:
        return 0.0
    total = 0.0
    for amount, unit in re.findall(r"([0-9.]+)(ms|s|m|h)", header_val):
        val = float(amount)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
    return total


class GroqDraftClient:
    """HTTP client for Groq Chat Completions with rate-limit-aware retry/backoff."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout: int = 60,
        max_retries: int = 6,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep_fn
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def draft_for_chunk(
        self,
        chunk: dict[str, Any],
        *,
        model: str,
        num_questions: int = 2,
    ) -> list[dict[str, Any]]:
        """Call Groq to draft candidate QA dicts for a single chunk."""
        user_content = (
            f"Document Title: {chunk.get('title', '')}\n"
            f"Authority: {chunk.get('source', '')} | Doc ID: {chunk.get('doc_id', '')} "
            f"| Page: {chunk.get('page', '')} | Section: {chunk.get('section', '')}\n\n"
            f"Chunk Text:\n{chunk['text']}\n\n"
            f"Draft {num_questions} distinct candidate QA pair(s) strictly from this chunk."
        )

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT.format(num_questions=num_questions),
                },
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.2,
            "max_tokens": 950 if model.startswith("qwen/") else 2000,
            "response_format": {"type": "json_object"},
        }
        # Keep reasoning concise on reasoning-capable models to save TPM budget
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(GROQ_CHAT_URL, json=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                last_err = exc
                self._sleep(min(30.0, 2.0 ** (attempt + 1)))
                continue

            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"].get("content") or ""
                # Proactive pacing if remaining tokens are low
                rem_tokens = resp.headers.get("x-ratelimit-remaining-tokens")
                reset_tokens = _parse_reset_seconds(resp.headers.get("x-ratelimit-reset-tokens"))
                if rem_tokens is not None and rem_tokens.isdigit() and int(rem_tokens) < 2200:
                    self._sleep(max(2.0, min(reset_tokens + 0.5, 25.0)))
                parsed = extract_json_payload(content)
                items = parsed.get("items", [])
                return items if isinstance(items, list) else []

            if resp.status_code == 429:
                retry_after = resp.headers.get("retry-after")
                reset_tokens = _parse_reset_seconds(resp.headers.get("x-ratelimit-reset-tokens"))
                wait_s = 0.0
                if retry_after:
                    try:
                        wait_s = float(retry_after)
                    except ValueError:
                        wait_s = _parse_reset_seconds(retry_after)
                wait_s = max(wait_s, reset_tokens, min(45.0, 4.0 * (attempt + 1)))
                last_err = RuntimeError(f"429 rate limited on {model}: {resp.text[:200]}")
                self._sleep(wait_s + 0.5)
                continue

            if resp.status_code == 400 and "response_format" in resp.text:
                # Some models reject json_object if output exceeds or format differs; retry without it
                payload.pop("response_format", None)
                last_err = RuntimeError(f"400 on {model}: {resp.text[:200]}")
                self._sleep(1.5)
                continue

            if resp.status_code >= 500:
                last_err = RuntimeError(f"{resp.status_code} server error on {model}: {resp.text[:200]}")
                self._sleep(min(30.0, 2.0 ** (attempt + 1)))
                continue

            raise RuntimeError(f"Groq API error {resp.status_code} on {model}: {resp.text[:300]}")

        raise RuntimeError(f"Exhausted retries for {chunk['chunk_id']} on {model}: {last_err}")


@dataclass
class GenerationSummary:
    """Summary stats for a draft QA generation run."""

    target_chunks: int = 0
    chunks_processed: int = 0
    chunks_succeeded: int = 0
    chunks_failed: int = 0
    items_written: int = 0
    items_rejected: int = 0
    by_source: dict[str, int] = field(default_factory=dict)
    by_question_type: dict[str, int] = field(default_factory=dict)
    by_draft_model: dict[str, int] = field(default_factory=dict)
    failed_chunk_ids: list[str] = field(default_factory=list)


def generate_draft_qa_batch(
    *,
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
    output_path: Path = Path("data/eval/draft_qa.jsonl"),
    seed_eval_path: Path = Path("data/eval/seed_10.jsonl"),
    report_path: Path = Path("data/eval/draft_qa_report.json"),
    target_chunks: int = 165,
    questions_per_chunk: int = 2,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seed: int = 42,
    client: GroqDraftClient | None = None,
    api_key: str | None = None,
    min_words: int = 100,
    verbose: bool = True,
) -> GenerationSummary:
    """Run resumable multi-model draft QA generation and write validated JSONL."""
    chunks_index = load_chunks_index(chunks_path)

    # Load existing seed + prior draft state so reruns resume cleanly
    existing_paths = [p for p in (seed_eval_path, output_path) if p.exists()]
    covered_chunks, max_qid, seen_eng, seen_rom, seen_dev = load_existing_eval_state(existing_paths)

    # Sample full deterministic target set (excluding seed_10 chunks), then skip already-done draft chunks
    seed_chunks, _, _, _, _ = load_existing_eval_state([seed_eval_path] if seed_eval_path.exists() else [])
    sampled_all = sample_diverse_chunks(
        chunks_index,
        target_total=target_chunks,
        exclude_chunk_ids=seed_chunks,
        min_words=min_words,
        seed=seed,
    )
    todo_chunks = [c for c in sampled_all if c["chunk_id"] not in covered_chunks]

    if client is None:
        resolved_key = api_key or resolve_groq_api_key()
        client = GroqDraftClient(resolved_key)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    next_qid_num = [max_qid + 1]
    summary = GenerationSummary(target_chunks=len(sampled_all))
    by_source: Counter[str] = Counter()
    by_qtype: Counter[str] = Counter()
    by_model: Counter[str] = Counter()

    # Shard todo_chunks round-robin across models so each worker uses its own model's TPM quota
    model_buckets: list[tuple[str, list[dict[str, Any]]]] = [
        (m, []) for m in models
    ]
    for idx, chunk in enumerate(todo_chunks):
        model_buckets[idx % len(model_buckets)][1].append(chunk)

    def _worker(model_id: str, bucket: list[dict[str, Any]]) -> None:
        draft_model_label = f"groq/{model_id}"
        for chunk in bucket:
            cid = chunk["chunk_id"]
            try:
                raw_items = client.draft_for_chunk(
                    chunk, model=model_id, num_questions=questions_per_chunk
                )
            except Exception as exc:
                with lock:
                    summary.chunks_processed += 1
                    summary.chunks_failed += 1
                    summary.failed_chunk_ids.append(cid)
                    if verbose:
                        print(f"[FAIL] {cid} ({model_id}): {exc}", flush=True)
                continue

            accepted_for_chunk: list[dict[str, Any]] = []
            rejected_here = 0

            with lock:
                for raw_cand in raw_items:
                    if not isinstance(raw_cand, dict):
                        rejected_here += 1
                        continue
                    qid = f"q_{next_qid_num[0]:04d}"
                    item, errs = build_schema_item(
                        raw_cand,
                        chunk,
                        qid=qid,
                        draft_model=draft_model_label,
                        chunks_index=chunks_index,
                    )
                    if item is None:
                        rejected_here += 1
                        continue

                    # Deduplicate across all 3 query scripts
                    k_eng = normalize_ws(item["query_english"]).lower()
                    k_rom = normalize_ws(item["query_romanized"]).lower()
                    k_dev = normalize_ws(item["query_devanagari"]).lower()
                    if k_eng in seen_eng or k_rom in seen_rom or k_dev in seen_dev:
                        rejected_here += 1
                        continue

                    seen_eng.add(k_eng)
                    seen_rom.add(k_rom)
                    seen_dev.add(k_dev)
                    next_qid_num[0] += 1
                    accepted_for_chunk.append(item)

                if accepted_for_chunk:
                    with output_path.open("a", encoding="utf-8") as out_fh:
                        for it in accepted_for_chunk:
                            out_fh.write(json.dumps(it, ensure_ascii=False) + "\n")
                            by_source[it["source_authority"]] += 1
                            by_qtype[it["question_type"]] += 1
                            by_model[it["draft_model"]] += 1
                    summary.chunks_succeeded += 1
                    summary.items_written += len(accepted_for_chunk)
                else:
                    summary.chunks_failed += 1
                    summary.failed_chunk_ids.append(cid)

                summary.chunks_processed += 1
                summary.items_rejected += rejected_here

                if verbose and (
                    summary.chunks_processed % 10 == 0
                    or summary.chunks_processed == len(todo_chunks)
                ):
                    print(
                        f"[PROGRESS] {summary.chunks_processed}/{len(todo_chunks)} chunks | "
                        f"written={summary.items_written} rejected={summary.items_rejected} "
                        f"failed_chunks={summary.chunks_failed}",
                        flush=True,
                    )

    if todo_chunks:
        with ThreadPoolExecutor(max_workers=len(model_buckets)) as pool:
            futures = [
                pool.submit(_worker, model_id, bucket)
                for model_id, bucket in model_buckets
                if bucket
            ]
            for fut in as_completed(futures):
                fut.result()

    summary.by_source = dict(sorted(by_source.items()))
    summary.by_question_type = dict(sorted(by_qtype.items()))
    summary.by_draft_model = dict(sorted(by_model.items()))

    report_payload = {
        "target_chunks": summary.target_chunks,
        "todo_chunks_this_run": len(todo_chunks),
        "chunks_processed": summary.chunks_processed,
        "chunks_succeeded": summary.chunks_succeeded,
        "chunks_failed": summary.chunks_failed,
        "items_written_this_run": summary.items_written,
        "items_rejected_this_run": summary.items_rejected,
        "by_source_this_run": summary.by_source,
        "by_question_type_this_run": summary.by_question_type,
        "by_draft_model_this_run": summary.by_draft_model,
        "failed_chunk_ids": summary.failed_chunk_ids,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
