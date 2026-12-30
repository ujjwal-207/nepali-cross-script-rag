#!/usr/bin/env python3
"""
Reproducible downloader & validator for the official financial corpus.

Reads `data/manifest.csv`, downloads each official PDF atomically (if missing or
--force is passed), rejects HTML/404 error pages, validates the `%PDF-` header
and `pdfinfo` page count, and writes a strict verification summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REQUIRED_COLUMNS = ["doc_id", "title", "source", "language", "year", "url", "filename"]
VALID_SOURCES = {"NRB", "SEBON", "NEPSE"}
VALID_LANGUAGES = {"ne", "en"}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_pdf_pages(path: Path) -> int | None:
    proc = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    m = re.search(r"^Pages:\s+(\d+)", proc.stdout, re.MULTILINE)
    return int(m.group(1)) if m else None


def is_valid_pdf(path: Path) -> tuple[bool, str, int | None]:
    if not path.exists():
        return False, "file does not exist", None
    size = path.stat().st_size
    if size < 1024:
        return False, f"file too small ({size} bytes)", None
    header = path.read_bytes()[:16]
    if not header.startswith(b"%PDF-"):
        return False, f"not a PDF (starts with {header!r})", None
    pages = get_pdf_pages(path)
    if pages is None or pages < 1:
        return False, "pdfinfo failed or 0 pages", None
    return True, "ok", pages


def download_pdf(url: str, dest: Path, retries: int = 3, timeout: int = 45) -> tuple[bool, str]:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    last_err = "unknown error"

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    last_err = f"HTTP {status}"
                    continue
                data = resp.read()
                if not data.startswith(b"%PDF-"):
                    ct = resp.headers.get("Content-Type", "")
                    last_err = f"non-PDF response (Content-Type={ct!r}, head={data[:32]!r})"
                    continue
                tmp_path.write_bytes(data)
                tmp_path.replace(dest)
                return True, f"downloaded ({len(data) / 1024:.1f} KB)"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = str(exc)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if attempt < retries:
            time.sleep(2 * attempt)

    return False, last_err


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REQUIRED_COLUMNS:
            raise ValueError(
                f"Manifest columns mismatch. Expected {REQUIRED_COLUMNS}, got {reader.fieldnames}"
            )
        rows = list(reader)

    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    seen_urls: set[str] = set()
    for idx, row in enumerate(rows, start=2):
        for col in REQUIRED_COLUMNS:
            if not (row.get(col) or "").strip():
                raise ValueError(f"Row {idx}: empty required field '{col}'")
        if row["source"] not in VALID_SOURCES:
            raise ValueError(f"Row {idx}: invalid source '{row['source']}'")
        if row["language"] not in VALID_LANGUAGES:
            raise ValueError(f"Row {idx}: invalid language '{row['language']}'")
        if row["doc_id"] in seen_ids:
            raise ValueError(f"Row {idx}: duplicate doc_id '{row['doc_id']}'")
        if row["filename"] in seen_files:
            raise ValueError(f"Row {idx}: duplicate filename '{row['filename']}'")
        if row["url"] in seen_urls:
            raise ValueError(f"Row {idx}: duplicate url '{row['url']}'")
        seen_ids.add(row["doc_id"])
        seen_files.add(row["filename"])
        seen_urls.add(row["url"])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify official PDFs from manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_pdfs"))
    parser.add_argument("--force", action="store_true", help="Re-download existing PDFs")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing files without downloading")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    failures = 0

    for idx, row in enumerate(rows, start=1):
        dest = args.out_dir / row["filename"]
        doc_id = row["doc_id"]

        if not args.verify_only and (args.force or not dest.exists()):
            print(f"[{idx:02d}/{len(rows)}] Downloading {doc_id} ...", flush=True)
            ok, msg = download_pdf(row["url"], dest)
            if not ok:
                print(f"  FAIL: {msg}", flush=True)
                failures += 1
                summary.append({"doc_id": doc_id, "filename": row["filename"], "status": "DOWNLOAD_FAILED", "error": msg})
                continue

        valid, reason, pages = is_valid_pdf(dest)
        if not valid:
            print(f"[{idx:02d}/{len(rows)}] INVALID {doc_id}: {reason}", flush=True)
            failures += 1
            summary.append({"doc_id": doc_id, "filename": row["filename"], "status": "INVALID_PDF", "error": reason})
            continue

        size_kb = round(dest.stat().st_size / 1024, 1)
        digest = sha256_file(dest)
        print(
            f"[{idx:02d}/{len(rows)}] OK {doc_id:<40} | {row['source']:<5} | {row['language']} | "
            f"{pages:>3} pp | {size_kb:>7.1f} KB | {digest[:12]}",
            flush=True,
        )
        summary.append({
            "doc_id": doc_id,
            "source": row["source"],
            "language": row["language"],
            "year": row["year"],
            "filename": row["filename"],
            "status": "OK",
            "pages": pages,
            "size_kb": size_kb,
            "sha256": digest,
        })

    # Check for orphan PDFs in out_dir not tracked in manifest
    expected_files = {r["filename"] for r in rows}
    orphans = sorted(p.name for p in args.out_dir.glob("*.pdf") if p.name not in expected_files)
    if orphans:
        print(f"\nWARNING: Orphan PDFs in {args.out_dir} not in manifest: {orphans}")

    report_path = args.out_dir.parent / "manifest_verification.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nVerified {len(rows) - failures}/{len(rows)} documents. Report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
