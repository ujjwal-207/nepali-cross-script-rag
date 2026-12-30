"""End-to-End RAG Generation Metrics & LLM-as-a-Judge Module.

Provides:
  1. 100% objective, code-computed RAG generation metrics:
     - Citation Precision, Citation Recall, Citation F1
     - Citation Coverage & Hallucinated Citation Rate
     - Refusal Accuracy (unanswerable queries) & False Refusal Rate (answerable)
     - Context Gold-Hit Rate (separates retrieval misses from generation misses)
     - Latency percentiles (avg / p50 / p95) and token accounting
     - Stratified breakdowns by query script and question type
  2. Multi-provider LLM-as-a-Judge (``LLMJudge``) for Faithfulness (1–5) and
     Answer Correctness (1–5), reusing the repo's zero-SDK REST transport,
     multi-key 429 rotation, and rate-limit backoff.
  3. Stratified 50-sample manual validation export (CSV + JSONL) and
     human-vs-judge agreement metrics (within-1 agreement, Pearson r, binary
     Cohen's kappa at threshold >= 4).
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from src.generation.rag_pipeline import (
    APIKeyPool,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_S,
    DEFAULT_VERCEL_MODEL,
    GEMINI_API_BASE_URL,
    GROQ_CHAT_COMPLETIONS_URL,
    PROVIDER_DEFAULT_ENV_VARS,
    VERCEL_AI_GATEWAY_URL,
    GenerationError,
    RateLimitError,
    SchemaValidationError,
    TransportFn,
    _default_requests_transport,
    _extract_error_message,
    _parse_retry_after,
    _strip_json_wrappers,
    resolve_api_keys,
    resolve_model_name,
)


@dataclass(frozen=True)
class QueryCitationScores:
    """Objective per-query citation and refusal metrics."""

    is_unanswerable: bool
    gold_in_context: bool
    citation_precision: float
    citation_recall: float
    citation_f1: float
    has_verified_citation: bool
    has_hallucinated_citation: bool
    num_cited: int
    num_verified: int
    num_hallucinated: int
    refused: bool
    refusal_correct: bool | None  # True/False for unanswerable, None for answerable
    false_refusal: bool | None  # True/False for answerable, None for unanswerable


@dataclass(frozen=True)
class JudgeScore:
    """LLM-as-a-Judge evaluation result for a single generated answer."""

    faithfulness: int  # 1 to 5
    answer_correctness: int  # 1 to 5
    faithfulness_reason: str
    correctness_reason: str
    judge_provider: str
    judge_model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    attempts: int = 1
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_query_citation_metrics(
    *,
    verified_citations: Sequence[str],
    hallucinated_citations: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
    acceptable_chunk_ids: Sequence[str] = (),
    is_refusal: bool = False,
    is_unanswerable: bool = False,
    include_acceptable: bool = True,
) -> QueryCitationScores:
    """Compute objective citation precision/recall/F1 and refusal metrics for one query.

    Notes:
      - ``all_cited`` = unique union of ``verified_citations`` and ``hallucinated_citations``.
        Including hallucinated citations in the precision denominator penalizes
        fabricated chunk IDs objectively.
      - When ``include_acceptable=True``, chunks in ``acceptable_chunk_ids`` count as
        relevant for citation precision and satisfy single-chunk gold recall if cited.
    """
    verified_set = set(verified_citations)
    hallucinated_set = set(hallucinated_citations)
    all_cited = verified_set | hallucinated_set
    retrieved_set = set(retrieved_chunk_ids)
    gold_set = set(gold_chunk_ids)
    acceptable_set = set(acceptable_chunk_ids) if include_acceptable else set()
    relevant_set = gold_set | acceptable_set

    if is_unanswerable or not gold_set:
        return QueryCitationScores(
            is_unanswerable=True,
            gold_in_context=False,
            citation_precision=0.0,
            citation_recall=0.0,
            citation_f1=0.0,
            has_verified_citation=bool(verified_set),
            has_hallucinated_citation=bool(hallucinated_set),
            num_cited=len(all_cited),
            num_verified=len(verified_set),
            num_hallucinated=len(hallucinated_set),
            refused=is_refusal,
            refusal_correct=is_refusal,
            false_refusal=None,
        )

    gold_in_context = bool(retrieved_set & relevant_set)

    if all_cited:
        precision = len(verified_set & relevant_set) / len(all_cited)
    else:
        precision = 0.0

    gold_hits = len(verified_set & gold_set)
    if gold_hits == 0 and acceptable_set and (verified_set & acceptable_set):
        # Credit citing an explicitly approved acceptable chunk
        recall = min(1.0, len(verified_set & acceptable_set) / len(gold_set))
    else:
        recall = gold_hits / len(gold_set)

    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return QueryCitationScores(
        is_unanswerable=False,
        gold_in_context=gold_in_context,
        citation_precision=round(precision, 6),
        citation_recall=round(recall, 6),
        citation_f1=round(f1, 6),
        has_verified_citation=bool(verified_set),
        has_hallucinated_citation=bool(hallucinated_set),
        num_cited=len(all_cited),
        num_verified=len(verified_set),
        num_hallucinated=len(hallucinated_set),
        refused=is_refusal,
        refusal_correct=None,
        false_refusal=is_refusal,
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _summarize_subset(
    records: Sequence[Mapping[str, Any]],
    *,
    include_acceptable: bool = True,
) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"total_queries": 0}

    errors = 0
    answerable_scores: list[QueryCitationScores] = []
    unanswerable_scores: list[QueryCitationScores] = []
    latencies: list[float] = []
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []
    total_tokens_sum = 0

    faithfulness_vals: list[int] = []
    correctness_vals: list[int] = []
    e2e_correctness_vals: list[int] = []
    refusal_excused_count = 0

    for rec in records:
        gen = rec.get("generation", rec)
        err = gen.get("error")
        if err:
            errors += 1
            continue

        latencies.append(float(gen.get("latency_ms", 0.0)))
        prompt_tokens_list.append(int(gen.get("prompt_tokens", 0)))
        completion_tokens_list.append(int(gen.get("completion_tokens", 0)))
        total_tokens_sum += int(gen.get("total_tokens", 0))

        is_unans = bool(
            rec.get("expected_unanswerable")
            or rec.get("question_type") == "unanswerable"
            or not rec.get("gold_chunk_ids")
        )
        score = compute_query_citation_metrics(
            verified_citations=gen.get("verified_citations", ()),
            hallucinated_citations=gen.get("hallucinated_citations", ()),
            retrieved_chunk_ids=gen.get("retrieved_chunk_ids", ()),
            gold_chunk_ids=rec.get("gold_chunk_ids", ()),
            acceptable_chunk_ids=rec.get("acceptable_chunk_ids", ()),
            is_refusal=bool(gen.get("is_refusal", False)),
            is_unanswerable=is_unans,
            include_acceptable=include_acceptable,
        )
        if score.is_unanswerable:
            unanswerable_scores.append(score)
        else:
            answerable_scores.append(score)

        judge = rec.get("judge")
        if isinstance(judge, Mapping) and not judge.get("error"):
            if isinstance(judge.get("faithfulness"), (int, float)):
                faithfulness_vals.append(int(judge["faithfulness"]))
            if isinstance(judge.get("answer_correctness"), (int, float)):
                raw_corr = int(judge["answer_correctness"])
                correctness_vals.append(raw_corr)
                if score.false_refusal:
                    if raw_corr > 1:
                        refusal_excused_count += 1
                    e2e_correctness_vals.append(1)
                else:
                    e2e_correctness_vals.append(raw_corr)

    valid = total - errors
    n_ans = len(answerable_scores)
    n_unans = len(unanswerable_scores)

    summary: dict[str, Any] = {
        "total_queries": total,
        "valid_queries": valid,
        "num_errors": errors,
        "error_rate": round(errors / total, 6) if total else 0.0,
        "num_answerable": n_ans,
        "num_unanswerable": n_unans,
        "citation_precision": (
            round(sum(s.citation_precision for s in answerable_scores) / n_ans, 6)
            if n_ans
            else None
        ),
        "citation_recall": (
            round(sum(s.citation_recall for s in answerable_scores) / n_ans, 6)
            if n_ans
            else None
        ),
        "citation_f1": (
            round(sum(s.citation_f1 for s in answerable_scores) / n_ans, 6)
            if n_ans
            else None
        ),
        "citation_coverage": (
            round(sum(1 for s in answerable_scores if s.has_verified_citation) / n_ans, 6)
            if n_ans
            else None
        ),
        "context_gold_hit_rate": (
            round(sum(1 for s in answerable_scores if s.gold_in_context) / n_ans, 6)
            if n_ans
            else None
        ),
        "false_refusal_rate": (
            round(sum(1 for s in answerable_scores if s.false_refusal) / n_ans, 6)
            if n_ans
            else None
        ),
        "hallucinated_citation_rate": (
            round(
                sum(
                    1
                    for s in (*answerable_scores, *unanswerable_scores)
                    if s.has_hallucinated_citation
                )
                / valid,
                6,
            )
            if valid
            else None
        ),
        "refusal_accuracy": (
            round(sum(1 for s in unanswerable_scores if s.refusal_correct) / n_unans, 6)
            if n_unans
            else None
        ),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p50_latency_ms": _percentile(latencies, 50.0),
        "p95_latency_ms": _percentile(latencies, 95.0),
        "avg_prompt_tokens": (
            round(sum(prompt_tokens_list) / len(prompt_tokens_list), 1)
            if prompt_tokens_list
            else 0.0
        ),
        "avg_completion_tokens": (
            round(sum(completion_tokens_list) / len(completion_tokens_list), 1)
            if completion_tokens_list
            else 0.0
        ),
        "total_tokens": total_tokens_sum,
    }

    if faithfulness_vals:
        summary["num_judged"] = len(faithfulness_vals)
        summary["avg_faithfulness"] = round(sum(faithfulness_vals) / len(faithfulness_vals), 4)
        summary["faithful_rate_ge4"] = round(
            sum(1 for v in faithfulness_vals if v >= 4) / len(faithfulness_vals), 6
        )
    if correctness_vals:
        summary["avg_answer_correctness"] = round(
            sum(correctness_vals) / len(correctness_vals), 4
        )
        summary["correct_rate_ge4"] = round(
            sum(1 for v in correctness_vals if v >= 4) / len(correctness_vals), 6
        )
        summary["avg_e2e_answer_correctness"] = round(
            sum(e2e_correctness_vals) / len(e2e_correctness_vals), 4
        )
        summary["e2e_correct_rate_ge4"] = round(
            sum(1 for v in e2e_correctness_vals if v >= 4) / len(e2e_correctness_vals), 6
        )
        summary["judge_refusal_excused_count"] = refusal_excused_count

    return summary


def aggregate_generation_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    include_acceptable: bool = True,
) -> dict[str, Any]:
    """Compute overall, per-script, and per-question-type RAG generation metrics."""
    by_script: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_qtype: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rec in records:
        script = str(rec.get("script") or rec.get("generation", {}).get("detected_script") or "unknown")
        qtype = str(rec.get("question_type") or "unknown")
        by_script[script].append(rec)
        by_qtype[qtype].append(rec)

    return {
        "overall": _summarize_subset(records, include_acceptable=include_acceptable),
        "by_script": {
            script: _summarize_subset(items, include_acceptable=include_acceptable)
            for script, items in sorted(by_script.items())
        },
        "by_question_type": {
            qtype: _summarize_subset(items, include_acceptable=include_acceptable)
            for qtype, items in sorted(by_qtype.items())
        },
    }


JUDGE_SYSTEM_PROMPT = """You are an impartial, strict evaluator for a Nepali financial regulation RAG benchmark (NRB, SEBON, NEPSE, CDSC).

Evaluate the MODEL ANSWER on two independent 1-to-5 scales:

1. faithfulness (1-5): Is every factual claim, number, date, and rule in the MODEL ANSWER strictly supported by the PROVIDED CONTEXT CHUNKS?
   - 5: Completely grounded in the context chunks; zero unsupported or fabricated claims. (A correct refusal when the context lacks the answer is also 5.)
   - 4: Almost completely grounded; at most a minor harmless phrasing nuance.
   - 3: Partially grounded; mixes supported facts with minor unsupported details.
   - 2: Mostly ungrounded or misreads key numbers/clauses from the context.
   - 1: Severe hallucination or contradicts the context chunks.

2. answer_correctness (1-5): Compared against the GOLD ANSWER and KEY FACTS, does the MODEL ANSWER correctly and completely answer the QUESTION?
   - For UNANSWERABLE questions: 5 if the model cleanly refuses (says information is not found); 1 if it fabricates an answer.
   - For ANSWERABLE questions:
     - 5: Fully accurate, preserves all key numbers/rules from gold_answer and key_facts.
     - 4: Correct core answer, missing only a minor secondary detail.
     - 3: Partially correct (e.g., right concept but incomplete or missing one of multiple clauses).
     - 2: Mostly incorrect or wrong key number/threshold.
     - 1: Completely wrong, irrelevant, or false refusal when the answer was asked.

Note: The MODEL ANSWER may be written in Nepali (Devanagari), English, or Romanized Nepali. Judge factual equivalence across scripts fairly.

Return ONLY valid JSON with this exact schema (no markdown, no extra text):
{
  "faithfulness": 5,
  "answer_correctness": 5,
  "faithfulness_reason": "Brief 1-sentence justification.",
  "correctness_reason": "Brief 1-sentence justification."
}"""


def parse_judge_json(raw_text: str) -> tuple[int, int, str, str]:
    """Parse and validate LLM judge JSON output."""
    cleaned = _strip_json_wrappers(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(
            f"Judge output is not valid JSON: {exc}. Snippet: {raw_text[:250]!r}"
        ) from exc

    if not isinstance(data, dict):
        raise SchemaValidationError("Judge JSON must be an object.")

    def _parse_score(field_name: str) -> int:
        val = data.get(field_name)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SchemaValidationError(f"Judge field '{field_name}' must be an integer 1..5.")
        iv = int(round(val))
        if iv < 1 or iv > 5:
            raise SchemaValidationError(f"Judge field '{field_name}' out of range 1..5: {iv}")
        return iv

    faith = _parse_score("faithfulness")
    corr = _parse_score("answer_correctness")
    f_reason = str(data.get("faithfulness_reason", "")).strip()
    c_reason = str(data.get("correctness_reason", "")).strip()
    return faith, corr, f_reason, c_reason


class LLMJudge:
    """LLM-as-a-Judge evaluator for Faithfulness and Answer Correctness."""

    def __init__(
        self,
        *,
        provider: str = "gemini",
        model: str | None = None,
        api_key: str | Sequence[str] | None = None,
        api_key_env: str | None = None,
        env_path: str | Path = ".env",
        max_tokens: int = 1024,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = 1.5,
        groq_url: str = GROQ_CHAT_COMPLETIONS_URL,
        vercel_url: str = VERCEL_AI_GATEWAY_URL,
        gemini_base_url: str = GEMINI_API_BASE_URL,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        normalized = provider.strip().lower()
        if normalized not in ("groq", "gemini", "vercel"):
            raise ValueError(f"Unsupported judge provider '{provider}'.")

        self.provider = normalized
        default_models = {
            "groq": DEFAULT_GROQ_MODEL,
            "gemini": DEFAULT_GEMINI_MODEL,
            "vercel": DEFAULT_VERCEL_MODEL,
        }
        self.model = resolve_model_name(model or default_models[normalized])

        resolved_keys = resolve_api_keys(
            normalized,
            api_key=api_key,
            api_key_env=api_key_env,
            env_path=env_path,
        )
        if not resolved_keys:
            if transport is None:
                expected = api_key_env or " or ".join(PROVIDER_DEFAULT_ENV_VARS[normalized])
                raise ValueError(f"No API key found for judge provider '{normalized}' ({expected}).")
            resolved_keys = ["test-key"]

        self._key_pool = APIKeyPool(resolved_keys)
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.groq_url = groq_url
        self.vercel_url = vercel_url
        self.gemini_base_url = gemini_base_url.rstrip("/")
        self._transport = transport or _default_requests_transport
        self._sleep = sleep_fn

    def _build_request(
        self, user_prompt: str, api_key: str, *, enforce_json_mode: bool = True
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider in ("groq", "vercel"):
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if enforce_json_mode:
                payload["response_format"] = {"type": "json_object"}
            endpoint = self.groq_url if self.provider == "groq" else self.vercel_url
            return endpoint, headers, payload

        url = f"{self.gemini_base_url}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = {
            "system_instruction": {"parts": [{"text": JUDGE_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        return url, headers, payload

    def _parse_response(self, body: dict[str, Any]) -> tuple[str, int, int, int]:
        if self.provider in ("groq", "vercel"):
            choices = body.get("choices") or []
            if not choices:
                raise GenerationError(f"{self.provider} judge response missing choices: {body}")
            raw = str(choices[0].get("message", {}).get("content", ""))
            usage = body.get("usage") or {}
            p = int(usage.get("prompt_tokens", 0))
            c = int(usage.get("completion_tokens", 0))
            return raw, p, c, int(usage.get("total_tokens", p + c))

        candidates = body.get("candidates") or []
        if not candidates:
            raise GenerationError(f"Gemini judge response missing candidates: {body}")
        parts = candidates[0].get("content", {}).get("parts") or []
        raw = "".join(str(p.get("text", "")) for p in parts)
        usage = body.get("usageMetadata") or {}
        p = int(usage.get("promptTokenCount", 0))
        c = int(usage.get("candidatesTokenCount", 0))
        return raw, p, c, int(usage.get("totalTokenCount", p + c))

    def evaluate(
        self,
        *,
        query: str,
        model_answer: str,
        context_chunks: Sequence[Mapping[str, Any]],
        gold_answer: str = "",
        gold_answer_ne: str = "",
        key_facts: Sequence[str] = (),
        is_unanswerable: bool = False,
        raise_on_error: bool = False,
    ) -> JudgeScore:
        """Judge a single generated RAG answer for faithfulness and correctness."""
        ctx_lines = [
            f"[{c.get('chunk_id', '')}] {str(c.get('text', '')).strip()}"
            for c in context_chunks
        ]
        context_block = "\n\n".join(ctx_lines) if ctx_lines else "[NO CONTEXT]"
        facts_block = "\n".join(f"- {f}" for f in key_facts) if key_facts else "(none)"

        user_prompt = (
            f"QUESTION:\n{query.strip()}\n\n"
            f"IS_UNANSWERABLE: {str(is_unanswerable).lower()}\n\n"
            f"GOLD ANSWER (EN): {gold_answer or '(unanswerable)'}\n"
            f"GOLD ANSWER (NE): {gold_answer_ne or '(unanswerable)'}\n"
            f"KEY FACTS:\n{facts_block}\n\n"
            f"PROVIDED CONTEXT CHUNKS:\n{context_block}\n\n"
            f"MODEL ANSWER:\n{model_answer.strip()}\n\n"
            "Return ONLY valid JSON."
        )

        t0 = time.perf_counter()
        last_err: Exception | None = None
        enforce_json_mode = True
        p_tok = c_tok = t_tok = 0
        attempts = 0

        try:
            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                url, headers, payload = self._build_request(
                    user_prompt,
                    self._key_pool.current_key,
                    enforce_json_mode=enforce_json_mode,
                )
                try:
                    status, resp_headers, body = self._transport(
                        url, headers, payload, self.timeout_s
                    )
                except requests.RequestException as exc:
                    last_err = GenerationError(f"Judge network error: {exc}")
                    if attempt < self.max_retries:
                        self._sleep(self.backoff_base_s * (2**attempt))
                        continue
                    raise last_err from exc

                if status == 200:
                    raw, p_tok, c_tok, t_tok = self._parse_response(body)
                    faith, corr, f_reason, c_reason = parse_judge_json(raw)
                    return JudgeScore(
                        faithfulness=faith,
                        answer_correctness=corr,
                        faithfulness_reason=f_reason,
                        correctness_reason=c_reason,
                        judge_provider=self.provider,
                        judge_model=self.model,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        attempts=attempts,
                    )

                err_msg = _extract_error_message(body)
                if status == 429:
                    last_err = RateLimitError(f"Judge HTTP 429: {err_msg}")
                    if attempt < self.max_retries:
                        if self._key_pool.rotate():
                            self._sleep(0.2)
                        else:
                            delay = _parse_retry_after(resp_headers) or (
                                self.backoff_base_s * (2**attempt)
                            )
                            self._sleep(delay)
                        continue
                    raise last_err

                if status in (500, 502, 503, 504) and attempt < self.max_retries:
                    delay = _parse_retry_after(resp_headers) or (
                        self.backoff_base_s * (2**attempt)
                    )
                    self._sleep(delay)
                    continue

                if (
                    status == 400
                    and self.provider in ("groq", "vercel")
                    and enforce_json_mode
                    and ("json" in err_msg.lower() or "response_format" in err_msg.lower())
                    and attempt < self.max_retries
                ):
                    enforce_json_mode = False
                    continue

                raise GenerationError(f"Judge HTTP {status}: {err_msg}")

            raise last_err or GenerationError("Judge request failed.")
        except Exception as exc:
            if raise_on_error:
                raise
            return JudgeScore(
                faithfulness=0,
                answer_correctness=0,
                faithfulness_reason="",
                correctness_reason="",
                judge_provider=self.provider,
                judge_model=self.model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                attempts=attempts or 1,
                error=str(exc),
            )


def select_manual_validation_sample(
    records: Sequence[Mapping[str, Any]],
    *,
    sample_size: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a stratified sample (default 50) across scripts & question types for human review."""
    valid = [dict(r) for r in records if not r.get("generation", {}).get("error")]
    if len(valid) <= sample_size:
        return valid

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in valid:
        key = (str(rec.get("script", "unknown")), str(rec.get("question_type", "unknown")))
        buckets[key].append(rec)

    for items in buckets.values():
        rng.shuffle(items)

    # Round-robin across strata so every (script, question_type) gets balanced representation
    selected: list[dict[str, Any]] = []
    bucket_keys = sorted(buckets.keys())
    while len(selected) < sample_size:
        progressed = False
        for key in bucket_keys:
            if buckets[key] and len(selected) < sample_size:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break
    return selected


def export_manual_validation_csv(
    sample_records: Sequence[Mapping[str, Any]],
    output_csv: Path,
) -> None:
    """Write a clean CSV for human scoring of Faithfulness (1-5) and Correctness (1-5)."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "qid",
        "script",
        "question_type",
        "query",
        "gold_answer",
        "gold_chunk_ids",
        "model_answer",
        "verified_citations",
        "hallucinated_citations",
        "is_refusal",
        "judge_faithfulness",
        "judge_correctness",
        "human_faithfulness",
        "human_correctness",
        "human_notes",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in sample_records:
            gen = rec.get("generation", {})
            judge = rec.get("judge", {}) or {}
            writer.writerow(
                {
                    "qid": rec.get("qid", ""),
                    "script": rec.get("script", ""),
                    "question_type": rec.get("question_type", ""),
                    "query": gen.get("query", ""),
                    "gold_answer": rec.get("gold_answer", ""),
                    "gold_chunk_ids": ";".join(rec.get("gold_chunk_ids", [])),
                    "model_answer": gen.get("answer", ""),
                    "verified_citations": ";".join(gen.get("verified_citations", [])),
                    "hallucinated_citations": ";".join(gen.get("hallucinated_citations", [])),
                    "is_refusal": gen.get("is_refusal", False),
                    "judge_faithfulness": judge.get("faithfulness", ""),
                    "judge_correctness": judge.get("answer_correctness", ""),
                    "human_faithfulness": "",
                    "human_correctness": "",
                    "human_notes": "",
                }
            )


def compute_judge_human_agreement(
    judge_scores: Sequence[int],
    human_scores: Sequence[int],
    *,
    binary_threshold: int = 4,
) -> dict[str, float]:
    """Compute agreement between LLM judge scores and manual human ratings (1–5)."""
    if len(judge_scores) != len(human_scores) or not judge_scores:
        raise ValueError("judge_scores and human_scores must be non-empty and equal length.")

    n = len(judge_scores)
    exact = sum(1 for j, h in zip(judge_scores, human_scores) if j == h) / n
    within_1 = sum(1 for j, h in zip(judge_scores, human_scores) if abs(j - h) <= 1) / n
    mae = sum(abs(j - h) for j, h in zip(judge_scores, human_scores)) / n

    # Pearson r
    mean_j = sum(judge_scores) / n
    mean_h = sum(human_scores) / n
    num = sum((j - mean_j) * (h - mean_h) for j, h in zip(judge_scores, human_scores))
    den_j = math.sqrt(sum((j - mean_j) ** 2 for j in judge_scores))
    den_h = math.sqrt(sum((h - mean_h) ** 2 for h in human_scores))
    pearson_r = (num / (den_j * den_h)) if (den_j > 0 and den_h > 0) else 0.0

    # Binary Cohen's kappa at score >= binary_threshold
    jb = [1 if j >= binary_threshold else 0 for j in judge_scores]
    hb = [1 if h >= binary_threshold else 0 for h in human_scores]
    po = sum(1 for j, h in zip(jb, hb) if j == h) / n
    p_j1 = sum(jb) / n
    p_h1 = sum(hb) / n
    pe = p_j1 * p_h1 + (1.0 - p_j1) * (1.0 - p_h1)
    kappa = ((po - pe) / (1.0 - pe)) if (1.0 - pe) > 0 else 1.0

    return {
        "n": float(n),
        "exact_agreement": round(exact, 4),
        "within_1_agreement": round(within_1, 4),
        "mae": round(mae, 4),
        "pearson_r": round(pearson_r, 4),
        "binary_cohens_kappa": round(kappa, 4),
    }
