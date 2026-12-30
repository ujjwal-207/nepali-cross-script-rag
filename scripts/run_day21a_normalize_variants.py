#!/usr/bin/env python3
"""Normalize the 82 Romanized spelling variants in test.jsonl.

Reads the 41 answerable items in ``data/eval/test.jsonl`` that have
``query_romanized_variants`` (2 variants each = 82 variant queries) and
normalizes each variant to Devanagari via ``GroqQueryNormalizer`` using the
exact same model (``qwen/qwen3.8-27b``) used for the base ``test.jsonl``
queries in ``results/retrieval/normalized_queries_qwen_qwen3.8-27b_test.json``.

Supports safe resumability: already-normalized variants without errors are
preserved on rerun.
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


def load_groq_key_pool(env_path: str | Path = ".env") -> list[str]:
    """Load one or more comma-separated GROQ_API_KEY values from env / .env."""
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


def collect_variant_targets(eval_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect (qid, variant_index, query_text) for all answerable items with variants."""
    targets: list[dict[str, Any]] = []
    for item in eval_items:
        if item.get("question_type") == "unanswerable" or item.get("evidence_mode") == "none":
            continue
        variants = item.get("query_romanized_variants") or []
        if not variants:
            continue
        qid = item["qid"]
        for idx, variant_text in enumerate(variants, start=1):
            targets.append(
                {
                    "variant_key": f"{qid}__v{idx}",
                    "qid": qid,
                    "variant_index": idx,
                    "base_query_romanized": item["query_romanized"],
                    "variant_query_romanized": variant_text,
                }
            )
    return targets


def _save_payload(
    output_path: Path,
    *,
    model: str,
    eval_path: Path,
    variants_by_key: dict[str, dict[str, Any]],
) -> None:
    entries = list(variants_by_key.values())
    latencies = [e["latency_ms"] for e in entries if e.get("error") is None]
    num_errors = sum(1 for e in entries if e.get("error") is not None)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_file": str(eval_path),
        "model": model,
        "num_items": len({e["qid"] for e in entries}),
        "num_variants": len(entries),
        "num_errors": num_errors,
        "diagnostics": {
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "total_prompt_tokens": sum(int(e.get("prompt_tokens", 0)) for e in entries),
            "total_completion_tokens": sum(int(e.get("completion_tokens", 0)) for e in entries),
            "total_tokens": sum(int(e.get("total_tokens", 0)) for e in entries),
        },
        "variants": variants_by_key,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize the 82 Romanized spelling variants in test.jsonl via Groq."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/eval/test.jsonl"),
        help="Path to frozen test.jsonl",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_GROQ_MODEL,
        help="Groq model ID (default matches base test.jsonl normalization)",
    )
    parser.add_argument(
        "--sleep-s",
        type=float,
        default=2.2,
        help="Delay in seconds between API calls to respect free-tier RPM limits",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (auto-derived from model slug if omitted)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-normalize even if cached non-error entries exist",
    )
    args = parser.parse_args()

    model_slug = args.model.replace("/", "_")
    output_path = args.output or Path(
        f"results/retrieval/normalized_romanized_variants_{model_slug}_test.json"
    )

    eval_items = load_eval_jsonl(args.eval_file)
    targets = collect_variant_targets(eval_items)
    print(
        f"Found {len(targets)} Romanized variants across "
        f"{len({t['qid'] for t in targets})} answerable test.jsonl items."
    )

    variants_by_key: dict[str, dict[str, Any]] = {}
    if output_path.exists() and not args.force:
        with output_path.open("r", encoding="utf-8") as fh:
            existing = json.load(fh)
        variants_by_key = dict(existing.get("variants", {}))
        cached_ok = sum(1 for v in variants_by_key.values() if v.get("error") is None)
        print(f"Loaded {cached_ok} cached non-error normalizations from {output_path}")

    pending = [
        t
        for t in targets
        if args.force
        or t["variant_key"] not in variants_by_key
        or variants_by_key[t["variant_key"]].get("error") is not None
    ]
    print(f"Pending API calls: {len(pending)} (model={args.model})")

    if not pending:
        print("All variants already normalized with zero errors. Nothing to do.")
        return 0

    key_pool = load_groq_key_pool()
    normalizers = [GroqQueryNormalizer(api_key=k, model=args.model) for k in key_pool]
    print(f"Using Groq key pool with {len(normalizers)} key(s).", flush=True)

    for i, target in enumerate(pending, start=1):
        vkey = target["variant_key"]
        normalizer = normalizers[(i - 1) % len(normalizers)]
        res = normalizer.normalize(target["variant_query_romanized"], force=True)
        variants_by_key[vkey] = {
            "variant_key": vkey,
            "qid": target["qid"],
            "variant_index": target["variant_index"],
            "original_query": res.original_query,
            "normalized_query": res.normalized_query,
            "was_normalized": res.was_normalized,
            "detected_script": res.detected_script,
            "model": res.model,
            "latency_ms": round(res.latency_ms, 2),
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "error": res.error,
        }
        status = "OK" if res.error is None else f"ERR: {res.error[:80]}"
        print(
            f"[{i:02d}/{len(pending):02d}] {vkey} ({res.latency_ms:.0f} ms) -> {status}",
            flush=True,
        )
        # Save after every 5 calls (and on the last call) for crash/rate-limit safety
        if i % 5 == 0 or i == len(pending):
            _save_payload(
                output_path,
                model=args.model,
                eval_path=args.eval_file,
                variants_by_key=variants_by_key,
            )
        if i < len(pending) and args.sleep_s > 0:
            time.sleep(args.sleep_s)

    final_errors = sum(1 for v in variants_by_key.values() if v.get("error") is not None)
    print(
        f"\nSaved {len(variants_by_key)} normalized variants to {output_path} "
        f"(errors={final_errors})."
    )
    return 0 if final_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
