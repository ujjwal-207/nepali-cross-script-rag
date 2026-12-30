#!/usr/bin/env python3
"""Symmetric English -> Nepali Devanagari Query Translation via Groq (qwen/qwen3.8-27b).

Mirrors ``src/retrieval/query_normalizer.py`` (same model ``qwen/qwen3.8-27b``,
``temperature=0.0``, and identical 11-term regulatory glossary) on
``query_english`` in ``data/eval/test.jsonl`` so cross-script query translation
(English -> Devanagari) can be compared symmetrically against Romanized ->
Devanagari query normalization.

Supports multi-key Groq rotation and crash-safe checkpointing every 10 queries.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.query_normalizer import (
    DEFAULT_GROQ_MODEL,
    GroqQueryNormalizer,
    load_env_key,
)

ENGLISH_TRANSLATION_SYSTEM_PROMPT = (
    "You are an expert Nepali financial and regulatory query translator.\n"
    "Translate the user's English question into clean, natural Nepali in "
    "Devanagari script suitable for searching official Nepal Rastra Bank (NRB), "
    "SEBON, NEPSE, and CDSC regulatory documents.\n"
    "Rules:\n"
    "1. Preserve the exact meaning, entities, percentages, numbers, clauses, "
    "and fiscal years (e.g., 2082/83 -> २०८२/८३).\n"
    "2. Translate common financial/regulatory terms into standard Nepali "
    "regulatory terminology (e.g., NRB -> नेपाल राष्ट्र बैंक, SEBON -> नेपाल धितोपत्र बोर्ड, "
    "monetary policy -> मौद्रिक नीति, unified directive -> एकीकृत निर्देशन, "
    "margin lending / share-backed loan -> शेयर धितो कर्जा, bank rate -> बैंकदर, "
    "policy rate -> नीतिगत दर, bonus share -> बोनस शेयर, right share -> हकप्रद शेयर, "
    "IPO -> प्राथमिक सार्वजनिक निष्कासन (आईपीओ), CD ratio -> कर्जा निक्षेप अनुपात (CD ratio)).\n"
    "3. Do NOT answer the question. Do NOT add facts or explanations.\n"
    "4. Output ONLY the translated Nepali Devanagari query as a single plain line "
    "with no quotes, prefixes, or markdown."
)


def load_groq_key_pool(env_path: str | Path = ".env") -> list[str]:
    raw = load_env_key("GROQ_API_KEY", env_path=env_path)
    if not raw:
        raise ValueError("GROQ_API_KEY not found in environment or .env file.")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise ValueError("GROQ_API_KEY is empty after splitting.")
    return keys


def load_eval_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(p * len(sorted_vals)), len(sorted_vals) - 1)
    return sorted_vals[idx]


def _save_payload(
    out_path: Path,
    *,
    model: str,
    eval_file: Path,
    records: dict[str, dict[str, Any]],
) -> None:
    vals = list(records.values())
    ok_lats = sorted(float(r["latency_ms"]) for r in vals if not r.get("error"))
    p_tok = sum(int(r.get("prompt_tokens", 0)) for r in vals)
    c_tok = sum(int(r.get("completion_tokens", 0)) for r in vals)
    num_errors = sum(1 for r in vals if r.get("error"))
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_file": str(eval_file),
        "model": model,
        "num_queries": len(vals),
        "num_errors": num_errors,
        "diagnostics": {
            "avg_trans_ms": round(sum(ok_lats) / len(ok_lats), 2) if ok_lats else 0.0,
            "p50_trans_ms": round(_percentile(ok_lats, 0.50), 2),
            "p95_trans_ms": round(_percentile(ok_lats, 0.95), 2),
            "total_prompt_tokens": p_tok,
            "total_completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "queries": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Translate English queries in test.jsonl to Nepali Devanagari via Groq."
    )
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/test.jsonl"))
    parser.add_argument("--split-name", type=str, default="test")
    parser.add_argument("--model", type=str, default=DEFAULT_GROQ_MODEL)
    parser.add_argument("--sleep-s", type=float, default=0.55)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    model_slug = args.model.replace("/", "_")
    out_path = args.output or Path(
        f"results/retrieval/translated_english_queries_{model_slug}_{args.split_name}.json"
    )

    eval_items = load_eval_jsonl(args.eval_file)
    records: dict[str, dict[str, Any]] = {}
    if out_path.exists() and not args.force:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        records = dict(existing.get("queries", {}))
        ok_count = sum(1 for r in records.values() if not r.get("error"))
        print(f"Loaded {ok_count}/{len(eval_items)} cached English translations from {out_path}")

    pending = [
        it
        for it in eval_items
        if args.force or it["qid"] not in records or records[it["qid"]].get("error") is not None
    ]
    print(f"Pending English -> Devanagari translations: {len(pending)} (model={args.model})")
    if not pending:
        return 0

    keys = load_groq_key_pool()
    translators = [
        GroqQueryNormalizer(
            api_key=k,
            model=args.model,
            system_prompt=ENGLISH_TRANSLATION_SYSTEM_PROMPT,
            fallback_on_error=False,
        )
        for k in keys
    ]
    print(f"Using Groq key pool with {len(translators)} key(s).", flush=True)

    for idx, item in enumerate(pending, start=1):
        qid = item["qid"]
        translator = translators[(idx - 1) % len(translators)]
        res = translator.normalize(item["query_english"], force=True)
        records[qid] = {
            "qid": qid,
            "query_english": item["query_english"],
            "translated_devanagari": res.normalized_query,
            "gold_devanagari": item.get("query_devanagari", ""),
            "was_translated": res.was_normalized,
            "latency_ms": round(res.latency_ms, 2),
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "error": res.error,
        }
        if idx % 10 == 0 or idx == len(pending):
            _save_payload(out_path, model=args.model, eval_file=args.eval_file, records=records)
            errs = sum(1 for r in records.values() if r.get("error"))
            print(
                f"  [{idx:03d}/{len(pending):03d}] saved ({len(records)}/{len(eval_items)} total, "
                f"errors={errs}, last={res.latency_ms:.0f} ms)",
                flush=True,
            )
        if idx < len(pending) and args.sleep_s > 0:
            time.sleep(args.sleep_s)

    final_errs = sum(1 for r in records.values() if r.get("error"))
    print(f"Completed English query translation -> {out_path} (errors={final_errs})")
    return 0 if final_errs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
