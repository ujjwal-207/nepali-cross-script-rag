#!/usr/bin/env python3
"""
Corpus Extraction Verifier: validates every document in data/manifest.csv has a
complete, clean extracted JSONL file with zero CMap corruption, zero PUA chars,
zero replacement characters, and exact page-count parity with the source PDF.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.cmap_detector import analyze_text_cmap


def main() -> int:
    manifest_path = Path("data/manifest.csv")
    raw_dir = Path("data/raw_pdfs")
    ext_dir = Path("data/processed/extracted")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    failures: list[str] = []
    report: list[dict] = []

    print(
        f"{'DOC_ID':<42} | {'METHOD':<28} | {'PAGES':>7} | {'DEV%':>6} | "
        f"{'ERR/1K':>6} | {'PUA':>3} | {'SPC':>3} | STATUS"
    )
    print("-" * 120)

    for row in rows:
        doc_id = row["doc_id"]
        pdf_path = raw_dir / row["filename"]
        jsonl_path = ext_dir / f"{doc_id}.jsonl"

        with pymupdf.open(pdf_path) as doc:
            pdf_pages = len(doc)

        if not jsonl_path.exists():
            print(f"{doc_id:<42} | {'MISSING':<28} | {'0/' + str(pdf_pages):>7} | {'-':>6} | {'-':>6} | {'-':>3} | {'-':>3} | FAIL (missing JSONL)")
            failures.append(f"{doc_id}: missing {jsonl_path}")
            continue

        records = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        full_text = "\n\n".join(r.get("text", "") for r in records)
        cmap = analyze_text_cmap(full_text)
        methods = sorted({r.get("extraction_method", "unknown") for r in records})
        method_str = ",".join(methods)[:28]

        doc_issues: list[str] = []
        if len(records) != pdf_pages:
            doc_issues.append(f"page_mismatch({len(records)}!={pdf_pages})")
        if cmap.is_cmap_corrupted:
            doc_issues.append(f"cmap_corrupted(err/1k={cmap.structural_error_per_1k})")
        if cmap.replacement_char_count > 0:
            doc_issues.append(f"replacement_chars={cmap.replacement_char_count}")
        if cmap.pua_char_count > 0:
            doc_issues.append(f"pua_chars={cmap.pua_char_count}")
        if cmap.space_before_combining_count > 0:
            doc_issues.append(f"space_before_comb={cmap.space_before_combining_count}")

        status = "PASS" if not doc_issues else "FAIL (" + ", ".join(doc_issues) + ")"
        if doc_issues:
            failures.append(f"{doc_id}: {', '.join(doc_issues)}")

        print(
            f"{doc_id:<42} | {method_str:<28} | {f'{len(records)}/{pdf_pages}':>7} | "
            f"{cmap.devanagari_ratio:>5.1%} | {cmap.structural_error_per_1k:>6.2f} | "
            f"{cmap.pua_char_count:>3} | {cmap.space_before_combining_count:>3} | {status}"
        )

        report.append(
            {
                "doc_id": doc_id,
                "source": row["source"],
                "language": row["language"],
                "pdf_pages": pdf_pages,
                "extracted_pages": len(records),
                "methods": methods,
                "cmap_audit": cmap.to_dict(),
                "passed": not doc_issues,
                "issues": doc_issues,
            }
        )

    out_path = ext_dir / "verification_report.json"
    out_path.write_text(
        json.dumps(
            {
                "total_docs": len(rows),
                "passed_docs": sum(1 for r in report if r["passed"]),
                "failed_docs": len(failures),
                "failures": failures,
                "documents": report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("-" * 120)
    print(f"Verified {len(rows)} documents: {len(rows) - len(failures)} PASSED, {len(failures)} FAILED.")
    print(f"Report saved to: {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
