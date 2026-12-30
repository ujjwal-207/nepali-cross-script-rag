#!/usr/bin/env python3
"""Resumable End-to-End RAG Generation Benchmark on Frozen test.jsonl.

Evaluates grounded RAG generation across all 230 test queries (206 answerable +
24 unanswerable) x 3 scripts (Devanagari, Romanized, English = 690 pairs per run).

Retrievers supported:
  - ``best_script_aware``:
      * devanagari -> rerank_bge-reranker-v2-m3_test.json (R@5=0.9563)
      * english    -> rerank_bge-reranker-v2-m3_test.json (R@5=0.8398)
      * romanized  -> norm_romanized_bge-m3_rerank_test.json (R@5=0.8689)
  - ``hybrid_rerank``:
      * all 3 scripts -> rerank_bge-reranker-v2-m3_test.json
  - ``bm25``:
      * all 3 scripts -> bm25_test.json

Unanswerable queries (24/230) are absent from Days 13-18 retrieval metric files,
so this script retrieves genuine top-k distractor chunks on CPU:
  - ``bm25`` -> BM25Retriever over Nepali corpus chunks
  - ``best_script_aware`` / ``hybrid_rerank`` -> BGE-M3 FAISS search using
    precomputed ``data/processed/embeddings/bge-m3/test_query_embeddings.npz``

Resumability & Key Swapping:
  - Every completed (qid, script) record is flushed immediately to JSONL.
  - Re-running the same command skips already-completed items automatically.
  - Swap keys anytime via ``.env``, ``--api-key "k1,k2"``, or ``--api-key-env``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.generation_metrics import (
    aggregate_generation_metrics,
    compute_query_citation_metrics,
)
from src.generation.rag_pipeline import (
    ContextChunk,
    GroundedRAGPipeline,
    resolve_model_name,
)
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


def sanitize_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


class DenseUnanswerableFallback:
    """Fast CPU FAISS lookup over precomputed BGE-M3 test query embeddings."""

    def __init__(self, embeddings_dir: Path) -> None:
        self._index = faiss.read_index(str(embeddings_dir / "index.faiss"))
        self._chunk_ids: list[str] = json.loads(
            (embeddings_dir / "chunk_ids.json").read_text(encoding="utf-8")
        )
        npz = np.load(embeddings_dir / "test_query_embeddings.npz", allow_pickle=True)
        qids = [str(q) for q in npz["qids"]]
        self._qid_to_idx = {q: i for i, q in enumerate(qids)}
        self._embs: dict[str, np.ndarray] = {
            script: np.asarray(npz[script], dtype=np.float32)
            for script in ("devanagari", "romanized", "english")
            if script in npz
        }

    def retrieve_ids(self, qid: str, script: str, top_k: int) -> list[tuple[str, float]]:
        idx = self._qid_to_idx.get(qid)
        if idx is None or script not in self._embs:
            return []
        vec = self._embs[script][idx : idx + 1].copy()
        faiss.normalize_L2(vec)
        scores, indices = self._index.search(vec, top_k)
        out: list[tuple[str, float]] = []
        for sc, ci in zip(scores[0], indices[0]):
            if ci >= 0:
                out.append((self._chunk_ids[int(ci)], float(sc)))
        return out


def load_retrieval_predictions(
    retriever: str, retrieval_dir: Path
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return mapping ``predictions[script][qid] -> list[pred_dict]``."""
    if retriever == "bm25":
        data = json.loads((retrieval_dir / "bm25_test.json").read_text(encoding="utf-8"))
        return {
            script: data["scripts"][script]["predictions"]
            for script in ("devanagari", "romanized", "english")
        }

    rerank_data = json.loads(
        (retrieval_dir / "rerank_bge-reranker-v2-m3_test.json").read_text(encoding="utf-8")
    )
    preds = {
        script: rerank_data["scripts"][script]["predictions"]
        for script in ("devanagari", "romanized", "english")
    }
    if retriever == "best_script_aware":
        norm_data = json.loads(
            (retrieval_dir / "norm_romanized_bge-m3_rerank_test.json").read_text(encoding="utf-8")
        )
        preds["romanized"] = norm_data["stages"]["hybrid_rrf_rerank"]["predictions"]
    return preds


def get_context_chunks(
    *,
    item: dict[str, Any],
    script: str,
    top_k: int,
    retriever: str,
    predictions: dict[str, dict[str, list[dict[str, Any]]]],
    chunks_map: dict[str, dict[str, Any]],
    bm25_fallback: BM25Retriever | None,
    dense_fallback: DenseUnanswerableFallback | None,
) -> tuple[list[ContextChunk], str]:
    """Return ``(chunks, retrieval_source)`` for a (qid, script) pair."""
    qid = item["qid"]
    preds = predictions.get(script, {}).get(qid, [])[:top_k]
    if preds:
        chunks: list[ContextChunk] = []
        for pred in preds:
            raw = chunks_map.get(pred["chunk_id"])
            if not raw:
                continue
            chunks.append(
                ContextChunk(
                    chunk_id=pred["chunk_id"],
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
        return chunks, "precomputed"

    # Unanswerable query fallback
    if retriever == "bm25" and bm25_fallback is not None:
        query_text = item[f"query_{script}"]
        return (
            [ContextChunk.from_obj(rc) for rc in bm25_fallback.retrieve(query_text, top_k=top_k)],
            "bm25_unanswerable_fallback",
        )

    if dense_fallback is not None:
        hits = dense_fallback.retrieve_ids(qid, script, top_k=top_k)
        chunks = []
        for rank, (cid, sc) in enumerate(hits, start=1):
            raw = chunks_map.get(cid)
            if not raw:
                continue
            chunks.append(
                ContextChunk(
                    chunk_id=cid,
                    text=raw["text"],
                    doc_id=raw.get("doc_id", ""),
                    title=raw.get("title", ""),
                    source=raw.get("source", ""),
                    page=raw.get("page"),
                    section=raw.get("section", ""),
                    score=round(sc, 6),
                    rank=rank,
                )
            )
        return chunks, "bge_m3_unanswerable_fallback"

    return [], "empty"


def load_existing_records(jsonl_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load latest record per (qid, script) from an existing JSONL run file."""
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return existing
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (str(rec["qid"]), str(rec["script"]))
            existing[key] = rec
    return existing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable end-to-end RAG benchmark on frozen test.jsonl."
    )
    parser.add_argument(
        "--retriever",
        choices=("best_script_aware", "hybrid_rerank", "bm25"),
        default="best_script_aware",
        help="Retriever configuration to benchmark (default: best_script_aware).",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "groq", "vercel"),
        default="gemini",
        help="LLM provider (default: gemini).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name or alias (e.g. gemini-3.5-flash-lite, qwen/qwen3.8-27b, openai/gpt-oss-120b).",
    )
    parser.add_argument(
        "--scripts",
        default="devanagari,romanized,english",
        help="Comma-separated query scripts to evaluate (default: devanagari,romanized,english).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks per query (default: 5).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Explicit API key or comma-separated keys for automatic 429 rotation.",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Custom environment variable name to load the API key from.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("data/eval/test.jsonl"),
        help="Path to frozen test.jsonl.",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to chunks.jsonl.",
    )
    parser.add_argument(
        "--retrieval-dir",
        type=Path,
        default=Path("results/retrieval"),
        help="Directory with precomputed retrieval JSON files.",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=Path("data/processed/embeddings/bge-m3"),
        help="Directory with precomputed BGE-M3 FAISS index and test_query_embeddings.npz.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/generation"),
        help="Output directory for JSONL predictions and summary JSON.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional custom run name (default: <retriever>__<provider>__<model>_test).",
    )
    parser.add_argument(
        "--romanized-lang",
        choices=("english", "nepali", "romanized"),
        default="english",
        help="Answer language for Romanized queries in auto mode (default: english).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Max retries on 429/5xx errors (default: 4).",
    )
    parser.add_argument(
        "--delay-s",
        type=float,
        default=0.0,
        help="Optional sleep delay (seconds) between requests to respect rate limits.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of (qid, script) items to run (for testing).",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-run items that previously failed with an error when resuming.",
    )
    parser.add_argument(
        "--stop-after-consecutive-errors",
        type=int,
        default=5,
        help="Stop gracefully after N consecutive errors (e.g. exhausted daily quota or network down; 0 disables). Default: 5.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify 100%% retrieval coverage across all queries/scripts without calling any LLM.",
    )
    return parser.parse_args()


def print_summary_table(summary: dict[str, Any], run_name: str) -> None:
    ov = summary["overall"]
    print(f"\n=== Summary: {run_name} ===")
    print(
        f"Total={ov['total_queries']} | Valid={ov['valid_queries']} | Errors={ov['num_errors']} "
        f"| Tokens={ov['total_tokens']:,} | AvgLat={ov['avg_latency_ms']:.0f}ms (p95={ov['p95_latency_ms']:.0f}ms)"
    )
    print(
        f"{'Script':12s} | {'CitP':>6s} | {'CitR':>6s} | {'CitF1':>6s} | {'Halluc':>6s} "
        f"| {'RefAcc':>6s} | {'FRef':>6s} | {'CtxHit':>6s}"
    )
    print("-" * 78)
    for label, row in [("OVERALL", ov), *summary["by_script"].items()]:
        def _fmt(val: Any) -> str:
            return f"{val:.3f}" if isinstance(val, (int, float)) else "  n/a"

        print(
            f"{label:12s} | {_fmt(row.get('citation_precision')):>6s} | "
            f"{_fmt(row.get('citation_recall')):>6s} | {_fmt(row.get('citation_f1')):>6s} | "
            f"{_fmt(row.get('hallucinated_citation_rate')):>6s} | "
            f"{_fmt(row.get('refusal_accuracy')):>6s} | "
            f"{_fmt(row.get('false_refusal_rate')):>6s} | "
            f"{_fmt(row.get('context_gold_hit_rate')):>6s}"
        )


def main() -> int:
    args = parse_args()
    scripts = [s.strip().lower() for s in args.scripts.split(",") if s.strip()]
    for s in scripts:
        if s not in ("devanagari", "romanized", "english"):
            raise ValueError(f"Unsupported script '{s}'.")

    test_items = load_jsonl(args.test_path)
    chunks_map = load_chunks_map(args.chunks_path)
    predictions = load_retrieval_predictions(args.retriever, args.retrieval_dir)

    bm25_fallback = BM25Retriever.from_jsonl(args.chunks_path) if args.retriever == "bm25" else None
    dense_fallback = (
        DenseUnanswerableFallback(args.embeddings_dir) if args.retriever != "bm25" else None
    )

    # Build ordered worklist: all (item, script) pairs
    worklist: list[tuple[dict[str, Any], str]] = [
        (item, script) for script in scripts for item in test_items
    ]
    if args.limit is not None:
        worklist = worklist[: args.limit]

    if args.dry_run:
        source_counts: dict[str, int] = {}
        empty_count = 0
        for item, script in worklist:
            chunks, src = get_context_chunks(
                item=item,
                script=script,
                top_k=args.top_k,
                retriever=args.retriever,
                predictions=predictions,
                chunks_map=chunks_map,
                bm25_fallback=bm25_fallback,
                dense_fallback=dense_fallback,
            )
            source_counts[src] = source_counts.get(src, 0) + 1
            if not chunks:
                empty_count += 1
        print(
            f"DRY RUN OK | retriever={args.retriever} | pairs={len(worklist)} "
            f"| top_k={args.top_k} | empty_context={empty_count} | sources={source_counts}"
        )
        return 0 if empty_count == 0 else 1

    pipeline = GroundedRAGPipeline(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        env_path=args.env_file,
        romanized_response_language=args.romanized_lang,
        max_retries=args.max_retries,
    )

    run_name = args.run_name or sanitize_slug(
        f"{args.retriever}__{pipeline.provider}__{resolve_model_name(pipeline.model)}_test"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / f"{run_name}.jsonl"
    summary_path = args.output_dir / f"{run_name}_summary.json"

    existing = load_existing_records(jsonl_path)
    skipped = 0
    ran = 0
    errors_this_session = 0
    consecutive_errors = 0

    print(
        f"Starting RAG Benchmark | run={run_name} | pairs={len(worklist)} "
        f"| already_done={len(existing)} | keys={pipeline.num_api_keys}"
    )

    with jsonl_path.open("a", encoding="utf-8") as out_fh:
        for idx, (item, script) in enumerate(worklist, start=1):
            qid = item["qid"]
            key = (qid, script)
            prev = existing.get(key)
            if prev is not None:
                prev_err = prev.get("generation", {}).get("error")
                if not prev_err or not args.retry_errors:
                    skipped += 1
                    continue

            query = item[f"query_{script}"]
            gold_ids = item.get("gold_chunk_ids", [])
            acceptable_ids = item.get("acceptable_chunk_ids", [])
            is_unans = item.get("question_type") == "unanswerable" or not gold_ids

            chunks, ret_src = get_context_chunks(
                item=item,
                script=script,
                top_k=args.top_k,
                retriever=args.retriever,
                predictions=predictions,
                chunks_map=chunks_map,
                bm25_fallback=bm25_fallback,
                dense_fallback=dense_fallback,
            )

            gen = pipeline.generate(query, chunks, query_script=script)
            if gen.error:
                errors_this_session += 1
                consecutive_errors += 1
            else:
                consecutive_errors = 0

            cit_scores = (
                compute_query_citation_metrics(
                    verified_citations=gen.verified_citations,
                    hallucinated_citations=gen.hallucinated_citations,
                    retrieved_chunk_ids=gen.retrieved_chunk_ids,
                    gold_chunk_ids=gold_ids,
                    acceptable_chunk_ids=acceptable_ids,
                    is_refusal=gen.is_refusal,
                    is_unanswerable=is_unans,
                )
                if not gen.error
                else None
            )

            record: dict[str, Any] = {
                "qid": qid,
                "script": script,
                "retriever": args.retriever,
                "retrieval_source": ret_src,
                "question_type": item.get("question_type"),
                "evidence_mode": item.get("evidence_mode"),
                "difficulty": item.get("difficulty"),
                "expected_unanswerable": is_unans,
                "gold_chunk_ids": gold_ids,
                "acceptable_chunk_ids": acceptable_ids,
                "gold_answer": item.get("gold_answer", ""),
                "gold_answer_ne": item.get("gold_answer_ne", ""),
                "key_facts": item.get("key_facts", []),
                "generation": gen.to_dict(),
                "citation_metrics": (
                    {
                        "gold_in_context": cit_scores.gold_in_context,
                        "citation_precision": cit_scores.citation_precision,
                        "citation_recall": cit_scores.citation_recall,
                        "citation_f1": cit_scores.citation_f1,
                        "refusal_correct": cit_scores.refusal_correct,
                        "false_refusal": cit_scores.false_refusal,
                    }
                    if cit_scores
                    else None
                ),
            }

            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_fh.flush()
            existing[key] = record
            ran += 1

            if ran % 10 == 0 or gen.error or idx == len(worklist):
                status_tag = f"ERR: {gen.error[:80]}" if gen.error else f"ok ({gen.latency_ms:.0f}ms)"
                print(
                    f"  [{idx}/{len(worklist)}] {qid} ({script}) -> {status_tag} "
                    f"| ran={ran} skipped={skipped} session_errs={errors_this_session}",
                    flush=True,
                )

            if (
                args.stop_after_consecutive_errors > 0
                and consecutive_errors >= args.stop_after_consecutive_errors
            ):
                print(
                    f"\nStopping early after {consecutive_errors} consecutive errors "
                    "(e.g., quota exhausted or network down). Swap API key and re-run "
                    "with --retry-errors to resume seamlessly.",
                    flush=True,
                )
                break

            if args.delay_s > 0:
                time.sleep(args.delay_s)

    # Deduplicated ordered records matching current worklist
    final_records = [
        existing[(item["qid"], script)]
        for item, script in worklist
        if (item["qid"], script) in existing
    ]
    metrics = aggregate_generation_metrics(final_records)
    summary_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "retriever": args.retriever,
        "provider": pipeline.provider,
        "model": pipeline.model,
        "scripts": scripts,
        "top_k": args.top_k,
        "jsonl_path": str(jsonl_path),
        "metrics": metrics,
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_summary_table(metrics, run_name)
    print(f"\nSaved predictions to {jsonl_path}")
    print(f"Saved summary to     {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
