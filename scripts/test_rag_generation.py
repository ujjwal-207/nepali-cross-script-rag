#!/usr/bin/env python3
"""RAG Generation Smoke Test: Run 5 grounded RAG queries with verified [chunk_id] citations.

Uses precomputed reranked retrieval results from ``results/retrieval/`` on
``data/eval/dev.jsonl`` (so it runs fast on CPU without loading embedding models)
and tests:
  - Devanagari, Romanized Nepali, and English answerable queries
  - A multi-clause / numerical query
  - An unanswerable query (verifying clean refusal)

API keys can be swapped anytime via:
  - Updating ``GROQ_API_KEY`` / ``GEMINI_API_KEY`` in ``.env`` or shell env
  - Passing ``--api-key gsk_...`` (or comma-separated ``key1,key2`` for rotation)
  - Passing ``--api-key-env GROQ_API_KEY_2`` to read a different env variable
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python scripts/test_rag_generation.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.rag_pipeline import ContextChunk, GroundedRAGPipeline
from src.retrieval.bm25 import BM25Retriever


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_chunks_map(path: Path) -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            chunks[obj["chunk_id"]] = obj
    return chunks


def select_five_test_cases(
    dev_items: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], str]]:
    """Select 5 diverse dev cases: (devanagari, romanized, english, multi/hard, unanswerable)."""
    answerable = [
        item for item in dev_items if item.get("question_type") != "unanswerable" and item.get("gold_chunk_ids")
    ]
    unanswerable = [
        item for item in dev_items if item.get("question_type") == "unanswerable" or not item.get("gold_chunk_ids")
    ]

    if len(answerable) < 4 or not unanswerable:
        raise ValueError(
            f"Expected at least 4 answerable and 1 unanswerable item in dev.jsonl; "
            f"found {len(answerable)} answerable and {len(unanswerable)} unanswerable."
        )

    picked: list[tuple[dict[str, Any], str]] = []
    used_qids: set[str] = set()

    # 1. Devanagari answerable
    first = answerable[0]
    picked.append((first, "devanagari"))
    used_qids.add(first["qid"])

    # 2. Romanized answerable
    second = next(item for item in answerable if item["qid"] not in used_qids)
    picked.append((second, "romanized"))
    used_qids.add(second["qid"])

    # 3. English answerable
    third = next(item for item in answerable if item["qid"] not in used_qids)
    picked.append((third, "english"))
    used_qids.add(third["qid"])

    # 4. Multi-clause (fallback to next answerable) in English
    multi = next(
        (
            item
            for item in answerable
            if item["qid"] not in used_qids and item.get("evidence_mode") == "multi"
        ),
        next(item for item in answerable if item["qid"] not in used_qids),
    )
    picked.append((multi, "english"))
    used_qids.add(multi["qid"])

    # 5. Unanswerable (refusal test)
    picked.append((unanswerable[0], "english"))
    return picked


def get_retrieved_chunks_for_query(
    retrieval_data: dict[str, Any],
    chunks_map: dict[str, dict[str, Any]],
    *,
    item: dict[str, Any],
    script: str,
    top_k: int,
    bm25_fallback: BM25Retriever | None = None,
) -> list[ContextChunk]:
    qid = item["qid"]
    preds = retrieval_data["scripts"][script]["predictions"].get(qid, [])[:top_k]
    result: list[ContextChunk] = []
    for pred in preds:
        cid = pred["chunk_id"]
        raw = chunks_map.get(cid)
        if not raw:
            continue
        result.append(
            ContextChunk(
                chunk_id=cid,
                text=raw["text"],
                doc_id=raw.get("doc_id", ""),
                title=raw.get("title", ""),
                source=raw.get("source", ""),
                page=raw.get("page"),
                section=raw.get("section", ""),
                score=pred.get("score"),
                rank=pred.get("rank"),
            )
        )
    if result or bm25_fallback is None:
        return result

    # Fallback for unanswerable queries absent from retrieval benchmark predictions:
    # retrieve real distractor chunks via BM25 so the LLM is genuinely tested on refusal.
    lookup_query = item.get("query_devanagari") or item[f"query_{script}"]
    return [ContextChunk.from_obj(rc) for rc in bm25_fallback.retrieve(lookup_query, top_k=top_k)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5 grounded RAG generation smoke tests on dev.jsonl."
    )
    parser.add_argument(
        "--provider",
        choices=("groq", "gemini", "vercel"),
        default="groq",
        help="LLM provider to call (default: groq).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name or alias (e.g. llama-3.3-70b, llama-3.1-8b, gemini-flash).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Explicit API key (or comma-separated keys for automatic 429 rotation).",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Custom environment variable name to read the API key from (e.g. GROQ_API_KEY_2).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )
    parser.add_argument(
        "--dev-path",
        type=Path,
        default=Path("data/eval/dev.jsonl"),
        help="Path to dev.jsonl.",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to chunks.jsonl.",
    )
    parser.add_argument(
        "--retrieval-path",
        type=Path,
        default=Path("results/retrieval/rerank_bge-reranker-v2-m3_dev.json"),
        help="Path to precomputed retrieval predictions JSON.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top retrieved chunks to supply as context (default: 5).",
    )
    parser.add_argument(
        "--response-language",
        choices=("auto", "english", "nepali", "romanized"),
        default="auto",
        help="Response language mode (default: auto).",
    )
    parser.add_argument(
        "--romanized-lang",
        choices=("english", "nepali", "romanized"),
        default="english",
        help="Answer language for Romanized Nepali queries in auto mode (default: english).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retries on 429/5xx errors (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/generation/rag_smoke_test.json"),
        help="Where to save JSON results.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected 5 queries and retrieved chunk IDs without calling any API.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    dev_items = load_jsonl(args.dev_path)
    chunks_map = load_chunks_map(args.chunks_path)
    retrieval_data = json.loads(args.retrieval_path.read_text(encoding="utf-8"))
    bm25_fallback = BM25Retriever.from_jsonl(args.chunks_path)

    test_cases = select_five_test_cases(dev_items)

    if args.dry_run:
        print(f"DRY RUN: {len(test_cases)} selected dev queries (top_k={args.top_k}):\n")
        for idx, (item, script) in enumerate(test_cases, start=1):
            query = item[f"query_{script}"]
            chunks = get_retrieved_chunks_for_query(
                retrieval_data,
                chunks_map,
                item=item,
                script=script,
                top_k=args.top_k,
                bm25_fallback=bm25_fallback,
            )
            print(
                f"[{idx}] {item['qid']} | script={script} | type={item.get('question_type')} "
                f"| gold={item.get('gold_chunk_ids')}"
            )
            print(f"    Q: {query}")
            print(f"    Retrieved: {[c.chunk_id for c in chunks]}\n")
        return 0

    pipeline = GroundedRAGPipeline(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        env_path=args.env_file,
        response_language=args.response_language,
        romanized_response_language=args.romanized_lang,
        max_retries=args.max_retries,
    )

    print(
        f"Running 5-query grounded RAG smoke test | provider={pipeline.provider} "
        f"| model={pipeline.model} | keys_loaded={pipeline.num_api_keys} | top_k={args.top_k}\n"
    )

    records: list[dict[str, Any]] = []
    errors = 0

    for idx, (item, script) in enumerate(test_cases, start=1):
        qid = item["qid"]
        query = item[f"query_{script}"]
        gold_ids = item.get("gold_chunk_ids", [])
        is_expected_unanswerable = (
            item.get("question_type") == "unanswerable" or not gold_ids
        )

        chunks = get_retrieved_chunks_for_query(
            retrieval_data,
            chunks_map,
            item=item,
            script=script,
            top_k=args.top_k,
            bm25_fallback=bm25_fallback,
        )
        res = pipeline.generate(query, chunks, query_script=script)

        if res.error:
            errors += 1

        gold_hit = (
            bool(set(res.verified_citations) & set(gold_ids))
            if not is_expected_unanswerable
            else res.is_refusal
        )

        print(
            f"[{idx}/5] {qid} ({script}, {item.get('question_type')}) "
            f"| refusal={res.is_refusal} | verified={list(res.verified_citations)} "
            f"| hallucinated={list(res.hallucinated_citations)} "
            f"| tokens={res.total_tokens} | {res.latency_ms:.0f}ms"
        )
        print(f"  Q: {query}")
        if res.error:
            print(f"  ERROR: {res.error}\n")
        else:
            print(f"  A: {res.answer}")
            print(f"  Check (gold_cited_or_refused): {gold_hit}\n")

        records.append(
            {
                "qid": qid,
                "script": script,
                "question_type": item.get("question_type"),
                "expected_unanswerable": is_expected_unanswerable,
                "gold_chunk_ids": gold_ids,
                "gold_cited_or_refused": gold_hit,
                "generation": res.to_dict(),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": pipeline.provider,
        "model": pipeline.model,
        "top_k": args.top_k,
        "num_queries": len(records),
        "num_errors": errors,
        "results": records,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved smoke test report to {args.output}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
