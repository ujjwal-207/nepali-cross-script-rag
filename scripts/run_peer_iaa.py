#!/usr/bin/env python3
"""CLI for Peer Inter-Annotator Agreement (IAA).

Modes:
  1. ``--export``: Samples a stratified 50-item blind subset from
     ``data/eval/nepse_cross_script_eval.jsonl`` (pairing unanswerable items
     with their top-1 BM25 candidate Nepali passage so ``is_answerable`` is
     genuinely blind) and exports BOTH:
       - ``data/eval/peer_iaa/peer_iaa_50_blind.csv`` (Google Sheets / Excel)
       - ``data/eval/peer_iaa/peer_iaa_50_review.html`` (standalone browser app)
       - ``data/eval/peer_iaa/peer_iaa_50_manifest.json`` (stratification manifest)

  2. ``--import-files FILE1 [FILE2 ...]``: Validates completed peer JSON/CSV
     submissions against ``data/eval/schema.json``, computes Cohen's kappa and
     Fleiss' kappa, saves ``results/peer_iaa_summary.json``, and (when
     ``--write-eval`` is passed) merges validated ``peer_verifications`` into
     ``data/eval/nepse_cross_script_eval.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.peer_iaa import (
    compute_peer_iaa_summary,
    export_blind_csv,
    export_standalone_html,
    load_peer_submission,
    sample_peer_iaa_subset,
)
from src.retrieval.bm25 import BM25Retriever, load_corpus


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_blind_items(
    sampled: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    bm25: BM25Retriever,
) -> list[dict[str, Any]]:
    """Attach Nepali evidence passages blindly (using top-1 BM25 distractor for unanswerable)."""
    blind_items: list[dict[str, Any]] = []
    for item in sampled:
        gold_ids = list(item.get("gold_chunk_ids") or [])
        if gold_ids:
            shown_ids = gold_ids
        else:
            # Blind distractor passage for unanswerable items so peer cannot tell by empty evidence
            top_hit = bm25.retrieve(item["query_devanagari"], top_k=1)
            shown_ids = [top_hit[0].chunk_id] if top_hit else []

        passages = []
        for cid in shown_ids:
            c = chunks_by_id[cid]
            passages.append(
                {
                    "chunk_id": cid,
                    "doc_id": c.get("doc_id", ""),
                    "page": int(c.get("page", 0)),
                    "text": c["text"],
                }
            )

        blind_items.append(
            {
                "qid": item["qid"],
                "source_authority": item.get("source_authority", ""),
                "query_devanagari": item["query_devanagari"],
                "query_romanized": item["query_romanized"],
                "query_english": item["query_english"],
                "evidence_passages": passages,
                "proposed_answer_en": item.get("gold_answer", ""),
                "proposed_answer_ne": item.get("gold_answer_ne", ""),
            }
        )
    return blind_items


def main() -> int:
    parser = argparse.ArgumentParser(description="Export or score Peer IAA.")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/eval/nepse_cross_script_eval.jsonl"),
    )
    parser.add_argument(
        "--chunks-file",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval/peer_iaa"))
    parser.add_argument("--n-items", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export", action="store_true", help="Export blind 50-item CSV + HTML app")
    parser.add_argument(
        "--import-files",
        type=Path,
        nargs="+",
        default=None,
        help="Completed peer JSON or CSV files to validate and score",
    )
    parser.add_argument(
        "--write-eval",
        action="store_true",
        help="Merge imported peer_verifications into --eval-file",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("results/peer_iaa_summary.json"),
    )
    args = parser.parse_args()

    if not args.export and not args.import_files:
        parser.error("Specify --export and/or --import-files.")

    eval_items = load_jsonl(args.eval_file)
    eval_by_qid = {it["qid"]: it for it in eval_items}

    if args.export:
        ne_chunks = load_corpus(args.chunks_file, languages=("ne",))
        chunks_by_id = {c["chunk_id"]: c for c in ne_chunks}
        bm25 = BM25Retriever(ne_chunks)

        sampled = sample_peer_iaa_subset(eval_items, n_items=args.n_items, seed=args.seed)
        blind_items = build_blind_items(sampled, chunks_by_id, bm25)

        csv_path = export_blind_csv(blind_items, args.out_dir / f"peer_iaa_{args.n_items}_blind.csv")
        html_path = export_standalone_html(
            blind_items, args.out_dir / f"peer_iaa_{args.n_items}_review.html"
        )
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "eval_file": str(args.eval_file),
            "n_items": len(sampled),
            "seed": args.seed,
            "by_question_type": dict(Counter(it["question_type"] for it in sampled)),
            "by_source_authority": dict(Counter(it["source_authority"] for it in sampled)),
            "qids": [it["qid"] for it in sampled],
        }
        manifest_path = args.out_dir / f"peer_iaa_{args.n_items}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"Exported {len(sampled)} blind Peer IAA items:")
        print(f"  CSV : {csv_path}")
        print(f"  HTML: {html_path}")
        print(f"  Manifest: {manifest_path}")
        print(f"  Stratification (question_type): {manifest['by_question_type']}")

    if args.import_files:
        submissions_by_annotator: dict[str, dict[str, dict[str, Any]]] = {}
        for path in args.import_files:
            records = load_peer_submission(path)
            for rec in records:
                ann = rec["annotator_id"]
                qid = rec["qid"]
                submissions_by_annotator.setdefault(ann, {})[qid] = {
                    "annotator_id": ann,
                    "verdict": rec["verdict"],
                    "is_answerable": rec["is_answerable"],
                    "notes": rec["notes"],
                }

        summary = compute_peer_iaa_summary(eval_by_qid, submissions_by_annotator)
        summary["created_at"] = datetime.now(timezone.utc).isoformat()
        summary["imported_files"] = [str(p) for p in args.import_files]
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved Peer IAA summary to {args.summary_out}")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

        if args.write_eval:
            updated_count = 0
            for item in eval_items:
                qid = item["qid"]
                existing = {pv["annotator_id"]: pv for pv in item.get("peer_verifications", [])}
                changed = False
                for ann, sub in submissions_by_annotator.items():
                    if qid in sub:
                        existing[ann] = sub[qid]
                        changed = True
                if changed:
                    item["peer_verifications"] = [existing[k] for k in sorted(existing.keys())]
                    updated_count += 1
            with args.eval_file.open("w", encoding="utf-8") as fh:
                for item in eval_items:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"Updated peer_verifications on {updated_count} items in {args.eval_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
