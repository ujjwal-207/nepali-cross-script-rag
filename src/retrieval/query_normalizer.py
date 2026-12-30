"""Query Normalization / Transliteration Pipeline.

Converts Romanized / code-mixed Nepali queries into clean Nepali Devanagari
before retrieval using a fast LLM (default: ``llama-3.1-8b-instant`` on Groq)
via the OpenAI-compatible REST endpoint using ``requests`` (zero extra SDK
dependencies).

Key design properties:
  1. Script-gated: queries already containing Devanagari characters are returned
     unchanged with 0 ms overhead unless ``force=True``.
  2. Deterministic & reproducible: ``temperature=0.0`` and strict output-only
     system prompt tailored to Nepali financial regulations (NRB, SEBON, NEPSE,
     CDSC).
  3. Resilient: exponential backoff on HTTP 429 / 5xx / transient network errors,
     respecting ``Retry-After`` headers, plus optional safe fallback to the
     original query on failure.
  4. Testable offline: supports an injectable ``transport`` callable so unit
     tests run deterministically without network access or API keys.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from src.retrieval.hybrid import has_devanagari_script

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_RETRIES = 4

SYSTEM_PROMPT = (
    "You are an expert Nepali financial and regulatory query normalizer.\n"
    "Convert the user's Romanized Nepali (including Nepali-English code-mixed) "
    "question into clean, natural Nepali in Devanagari script suitable for "
    "searching official Nepal Rastra Bank (NRB), SEBON, NEPSE, and CDSC "
    "regulatory documents.\n"
    "Rules:\n"
    "1. Preserve the exact meaning, entities, percentages, numbers, clauses, "
    "and fiscal years (e.g., 2082/83 -> २०८२/८३).\n"
    "2. Translate common financial/regulatory terms into standard Nepali "
    "regulatory terminology (e.g., NRB -> नेपाल राष्ट्र बैंक, SEBON -> नेपाल धितोपत्र बोर्ड, "
    "monetary policy -> मौद्रिक नीति, unified directive -> एकीकृत निर्देशन, "
    "margin lending / share dhito karja -> शेयर धितो कर्जा, bank rate -> बैंकदर, "
    "policy rate -> नीतिगत दर, bonus share -> बोनस शेयर, right share -> हकप्रद शेयर, "
    "IPO -> प्राथमिक सार्वजनिक निष्कासन (आईपीओ), CD ratio -> कर्जा निक्षेप अनुपात (CD ratio)).\n"
    "3. Do NOT answer the question. Do NOT add facts or explanations.\n"
    "4. Output ONLY the rewritten Nepali Devanagari query as a single plain line "
    "with no quotes, prefixes, or markdown."
)

# Common accidental LLM output prefixes and reasoning tags to strip cleanly
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_PREFIX_RE = re.compile(
    r"^(?:devanagari|nepali|output|query|rewritten(?:\s+query)?|translation)\s*:\s*",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class NormalizedQueryResult:
    """Result of normalizing a single user query."""

    original_query: str
    normalized_query: str
    was_normalized: bool
    detected_script: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error: str | None = None


def load_env_key(key_name: str, env_path: str | Path = ".env") -> str | None:
    """Read an API key from os.environ first, falling back to a local .env file."""
    val = os.environ.get(key_name)
    if val:
        return val.strip()

    path = Path(env_path)
    if not path.is_file():
        return None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key_name:
            cleaned = v.strip().strip('"').strip("'")
            if cleaned:
                return cleaned
    return None


def clean_normalized_output(raw_text: str) -> str:
    """Strip reasoning tags, whitespace, surrounding quotes, markdown ticks, and prefixes."""
    text = _THINK_RE.sub("", raw_text).strip()
    # Take first non-empty line if the model emitted extra commentary lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = lines[0]
    text = _PREFIX_RE.sub("", text).strip()
    text = text.strip("`").strip('"').strip("'").strip("“”‘’").strip()
    return text


TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, Mapping[str, str], dict[str, Any]]]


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


class GroqQueryNormalizer:
    """Romanized Nepali -> Devanagari query normalizer backed by Groq Chat Completions."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_GROQ_MODEL,
        api_url: str = GROQ_CHAT_COMPLETIONS_URL,
        system_prompt: str = SYSTEM_PROMPT,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = 1.0,
        fallback_on_error: bool = True,
        env_path: str | Path = ".env",
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else load_env_key("GROQ_API_KEY", env_path=env_path)
        if resolved_key and "," in resolved_key:
            first_key = next(
                (p.strip().strip('"').strip("'") for p in resolved_key.split(",") if p.strip()),
                "",
            )
            resolved_key = first_key or None
        if not resolved_key and transport is None:
            raise ValueError(
                "GROQ_API_KEY not found in environment or .env file. "
                "Set GROQ_API_KEY or pass api_key explicitly."
            )

        self._api_key = resolved_key or "test-key"
        self.model = model
        self.api_url = api_url
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.fallback_on_error = fallback_on_error
        self._transport = transport or _default_requests_transport
        self._sleep = sleep_fn

    def _call_groq(self, query: str) -> tuple[str, int, int, int, float]:
        """Execute Groq Chat Completions request with retry on 429/5xx.

        Returns ``(raw_content, prompt_tokens, completion_tokens, total_tokens, call_latency_ms)``,
        where ``call_latency_ms`` measures only the successful HTTP request/inference duration
        (excluding client-side HTTP 429 rate-limit backoff sleeps).
        """
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": query},
            ],
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t_req = time.perf_counter()
            try:
                status, resp_headers, body = self._transport(
                    self.api_url, headers, payload, self.timeout_s
                )
            except requests.RequestException as exc:
                last_err = exc
                if attempt < self.max_retries:
                    self._sleep(self.backoff_base_s * (2**attempt))
                    continue
                raise RuntimeError(f"Groq network error after {attempt + 1} attempts: {exc}") from exc
            req_ms = (time.perf_counter() - t_req) * 1000.0

            if status == 200:
                choices = body.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Groq response missing choices: {body}")
                raw_content = choices[0].get("message", {}).get("content", "")
                usage = body.get("usage") or {}
                return (
                    str(raw_content),
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                    int(usage.get("total_tokens", 0)),
                    req_ms,
                )

            err_msg = body.get("error", {}).get("message") if isinstance(body, dict) else str(body)
            last_err = RuntimeError(f"Groq HTTP {status}: {err_msg}")

            if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                retry_after = resp_headers.get("Retry-After") or resp_headers.get("retry-after")
                delay = self.backoff_base_s * (2**attempt)
                if retry_after:
                    try:
                        delay = max(float(retry_after), 0.1)
                    except ValueError:
                        pass
                self._sleep(delay)
                continue

            raise last_err

        raise last_err or RuntimeError("Groq request failed unexpectedly.")

    def normalize(self, query: str, *, force: bool = False) -> NormalizedQueryResult:
        """Normalize a Romanized Nepali query to Devanagari.

        Queries already containing Devanagari characters are returned as-is
        with ``was_normalized=False`` unless ``force=True``.
        """
        stripped = query.strip()
        if not stripped:
            return NormalizedQueryResult(
                original_query=query,
                normalized_query=query,
                was_normalized=False,
                detected_script="empty",
                model=self.model,
                latency_ms=0.0,
            )

        is_devanagari = has_devanagari_script(stripped)
        detected = "devanagari" if is_devanagari else "latin"

        if is_devanagari and not force:
            return NormalizedQueryResult(
                original_query=query,
                normalized_query=stripped,
                was_normalized=False,
                detected_script=detected,
                model=self.model,
                latency_ms=0.0,
            )

        t0 = time.perf_counter()
        try:
            raw_text, p_tok, c_tok, t_tok, latency_ms = self._call_groq(stripped)
            cleaned = clean_normalized_output(raw_text)
            if not cleaned:
                raise RuntimeError("Groq returned empty normalized query.")
            return NormalizedQueryResult(
                original_query=query,
                normalized_query=cleaned,
                was_normalized=True,
                detected_script=detected,
                model=self.model,
                latency_ms=round(latency_ms, 2),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if not self.fallback_on_error:
                raise
            return NormalizedQueryResult(
                original_query=query,
                normalized_query=stripped,
                was_normalized=False,
                detected_script=detected,
                model=self.model,
                latency_ms=round(latency_ms, 2),
                error=str(exc),
            )
