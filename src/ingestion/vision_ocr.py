#!/usr/bin/env python3
"""
Gemini Flash Vision OCR pipeline for CMap-corrupted or scanned Nepali PDFs.

Renders PDF pages to high-DPI PNG images (`pdftoppm` with PyMuPDF fallback),
transcribes each page to clean UTF-8 NFC Devanagari via the Gemini Vision API
with deterministic decoding (`temperature=0.0`), rate-limit sleep, exponential
backoff, per-page resume checkpointing, and automated post-OCR CMap validation.

Outputs JSONL files with the exact same schema as `src/ingestion/extract_pdf.py`.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf
import requests

from src.ingestion.cmap_detector import analyze_text_cmap

DEFAULT_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

OCR_SYSTEM_PROMPT = (
    "You are an exact, high-precision OCR engine for official Nepali financial and "
    "regulatory documents (Nepal Rastra Bank, SEBON, NEPSE). "
    "Transcribe every visible character faithfully into clean UTF-8 Devanagari Unicode."
)

OCR_USER_PROMPT = (
    "Transcribe ALL text on this document page verbatim into clean UTF-8 Nepali Unicode.\n"
    "Rules:\n"
    "1. Preserve every heading, paragraph number (e.g., १., २., (क)), footnote, URL, and number exactly as printed.\n"
    "2. Preserve English words/phrases/acronyms (e.g., Macroeconomic Report, 2026 July, www.nrb.org.np) in English as printed.\n"
    "3. Keep natural paragraph breaks (blank line between paragraphs). Preserve table rows cleanly if any.\n"
    "4. Do NOT translate, summarize, paraphrase, omit, or add commentary.\n"
    "5. Output ONLY the transcribed page text — no markdown code fences (```), no preamble, no explanation."
)


def load_dotenv_into_environ(dotenv_path: Path = Path(".env")) -> None:
    """Minimal .env loader (does not overwrite already-set environment variables)."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_gemini_api_key() -> str:
    load_dotenv_into_environ()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    return key.strip()


def render_pdf_pages(
    pdf_path: Path,
    out_dir: Path,
    dpi: int = 200,
    pages: list[int] | None = None,
) -> list[tuple[int, Path]]:
    """Render PDF pages to PNGs using `pdftoppm` (or PyMuPDF fallback).

    Returns a sorted list of `(page_num_1based, png_path)`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)

    target_pages = pages if pages is not None else list(range(1, total_pages + 1))
    rendered: list[tuple[int, Path]] = []

    use_pdftoppm = shutil.which("pdftoppm") is not None
    for pno in target_pages:
        if pno < 1 or pno > total_pages:
            raise ValueError(f"Page {pno} out of range 1..{total_pages} for {pdf_path.name}")
        png_path = out_dir / f"page_{pno:04d}.png"
        if not png_path.exists():
            if use_pdftoppm:
                prefix = out_dir / f"_tmp_{pno:04d}"
                cmd = [
                    "pdftoppm",
                    "-png",
                    "-r",
                    str(dpi),
                    "-f",
                    str(pno),
                    "-l",
                    str(pno),
                    "-singlefile",
                    str(pdf_path),
                    str(prefix),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(f"pdftoppm failed on {pdf_path.name} p.{pno}: {proc.stderr}")
                generated = Path(f"{prefix}.png")
                generated.rename(png_path)
            else:
                with pymupdf.open(pdf_path) as doc:
                    pix = doc[pno - 1].get_pixmap(dpi=dpi)
                    pix.save(str(png_path))
        rendered.append((pno, png_path))

    return rendered


def clean_ocr_output(text: str) -> str:
    """Normalize OCR output: strip accidental markdown fences and normalize to NFC."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def call_gemini_vision_ocr(
    image_path: Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 5,
    timeout_seconds: int = 90,
) -> tuple[str, dict[str, Any]]:
    """Call Gemini Vision REST API on a single PNG page with exponential backoff."""
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": OCR_SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": OCR_USER_PROMPT},
                    {"inlineData": {"mimeType": "image/png", "data": img_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "topP": 0.95,
            "maxOutputTokens": 8192,
        },
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                url,
                params={"key": api_key},
                json=payload,
                timeout=timeout_seconds,
            )
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise RuntimeError(f"Empty candidates from Gemini: {data}")
                parts = candidates[0].get("content", {}).get("parts", [])
                raw_text = "".join(p.get("text", "") for p in parts)
                usage = data.get("usageMetadata", {})
                return clean_ocr_output(raw_text), usage

            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, 2.0 ** (attempt + 1) * 2.0)
                print(
                    f"  [retry {attempt + 1}/{max_retries}] HTTP {resp.status_code} on {image_path.name}; "
                    f"sleeping {wait:.1f}s...",
                    file=sys.stderr,
                )
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                continue

            raise RuntimeError(f"Gemini API error HTTP {resp.status_code}: {resp.text[:400]}")
        except requests.RequestException as exc:
            wait = min(60.0, 2.0 ** (attempt + 1) * 2.0)
            print(
                f"  [retry {attempt + 1}/{max_retries}] Network error on {image_path.name}: {exc}; "
                f"sleeping {wait:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(wait)
            last_err = exc

    raise RuntimeError(f"Gemini Vision OCR failed after {max_retries} attempts: {last_err}")


def build_page_record(
    *,
    meta: dict[str, str],
    filename: str,
    page_num: int,
    text: str,
    extraction_method: str,
    ocr_model: str,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a page record matching `src/ingestion/extract_pdf.py` schema."""
    stripped = re.sub(r"\s+", "", text)
    total_chars = len(stripped)
    dev_chars = sum(1 for c in stripped if "\u0900" <= c <= "\u097f")
    ascii_letters = sum(1 for c in stripped if c.isascii() and c.isalpha())
    cmap = analyze_text_cmap(text)

    stats: dict[str, Any] = {
        "chars": total_chars,
        "devanagari_ratio": round(dev_chars / total_chars, 3) if total_chars else 0.0,
        "ascii_letter_ratio": round(ascii_letters / total_chars, 3) if total_chars else 0.0,
        "replacement_chars": text.count("\ufffd"),
        "deduped_fake_bold_lines": 0,
        "fonts_converted": [],
        "fonts_preserved": [],
        "ocr_model": ocr_model,
        "cmap_post_check": {
            "severity": cmap.severity,
            "is_cmap_corrupted": cmap.is_cmap_corrupted,
            "structural_error_per_1k": cmap.structural_error_per_1k,
            "known_corrupt_token_count": cmap.known_corrupt_token_count,
        },
    }
    if usage:
        stats["token_usage"] = usage

    return {
        "doc_id": meta.get("doc_id", Path(filename).stem),
        "title": meta.get("title", Path(filename).stem),
        "source": meta.get("source", "UNKNOWN"),
        "language": meta.get("language", "ne"),
        "year": meta.get("year", ""),
        "filename": filename,
        "page": page_num,
        "extraction_method": extraction_method,
        "text": text,
        "stats": stats,
    }


def ocr_pdf(
    pdf_path: Path,
    out_jsonl: Path,
    *,
    meta: dict[str, str] | None = None,
    api_key: str,
    model: str = DEFAULT_MODEL,
    dpi: int = 200,
    sleep_seconds: float = 4.5,
    render_dir: Path | None = None,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Run Vision OCR across all pages of a PDF with per-page checkpointing."""
    meta = meta or {}
    doc_id = meta.get("doc_id", pdf_path.stem)
    page_cache_dir = render_dir or (out_jsonl.parent / "ocr_pages" / doc_id)
    rendered_pages = render_pdf_pages(pdf_path, page_cache_dir, dpi=dpi)

    existing_by_page: dict[int, dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("text", "").strip():
                existing_by_page[int(rec["page"])] = rec

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for idx, (pno, png_path) in enumerate(rendered_pages):
        if pno in existing_by_page:
            print(f"  [cache] {doc_id} p.{pno}/{len(rendered_pages)}")
            records.append(existing_by_page[pno])
            continue

        print(f"  [ocr]   {doc_id} p.{pno}/{len(rendered_pages)} ({png_path.name})...")
        text, usage = call_gemini_vision_ocr(png_path, api_key=api_key, model=model)
        rec = build_page_record(
            meta=meta,
            filename=pdf_path.name,
            page_num=pno,
            text=text,
            extraction_method="gemini_vision_ocr",
            ocr_model=model,
            usage=usage,
        )
        records.append(rec)

        # Checkpoint immediately after every page so progress is never lost
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in sorted(records, key=lambda x: x["page"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        if idx < len(rendered_pages) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    records.sort(key=lambda x: x["page"])
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemini Flash Vision OCR for CMap-corrupted Nepali PDFs.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--audit-report", type=Path, default=Path("data/audit_report.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_pdfs"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/extracted"))
    parser.add_argument("--doc-id", action="append", help="Specific doc_id(s) from manifest to OCR")
    parser.add_argument("--from-audit", action="store_true", help="OCR all PDFs flagged CMAP_CORRUPTED or SCANNED in audit_report.json")
    parser.add_argument("--pdf", type=Path, help="OCR a single PDF directly")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--sleep", type=float, default=4.5, help="Seconds between API calls to respect provider rate limits")
    parser.add_argument("--no-resume", action="store_true", help="Re-OCR all pages even if output JSONL exists")
    args = parser.parse_args()

    api_key = get_gemini_api_key()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) not found in environment or .env.\n"
            "Add GEMINI_API_KEY=... to .env (obtain a key at https://aistudio.google.com/apikey).",
            file=sys.stderr,
        )
        return 1

    if args.pdf:
        out_path = args.out_dir / f"{args.pdf.stem}.jsonl"
        records = ocr_pdf(
            args.pdf,
            out_path,
            api_key=api_key,
            model=args.model,
            dpi=args.dpi,
            sleep_seconds=args.sleep,
            resume=not args.no_resume,
        )
        print(f"Done: {len(records)} pages -> {out_path}")
        return 0

    with args.manifest.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = {row["doc_id"]: row for row in csv.DictReader(f)}

    target_ids: list[str] = []
    if args.doc_id:
        target_ids.extend(args.doc_id)
    if args.from_audit:
        audit_data = json.loads(args.audit_report.read_text(encoding="utf-8"))
        file_to_doc_id = {row["filename"]: doc_id for doc_id, row in manifest_rows.items()}
        for entry in audit_data:
            if entry.get("verdict") in ("CMAP_CORRUPTED_NEEDS_VISION_OCR", "SCANNED_OR_EMPTY"):
                did = file_to_doc_id.get(entry["file"])
                if did and did not in target_ids:
                    target_ids.append(did)

    if not target_ids:
        print("Nothing to OCR. Pass --doc-id <id>, --from-audit, or --pdf <path>.")
        return 0

    for doc_id in target_ids:
        row = manifest_rows.get(doc_id)
        if not row:
            print(f"ERROR: doc_id '{doc_id}' not found in {args.manifest}", file=sys.stderr)
            return 1
        pdf_path = args.raw_dir / row["filename"]
        out_path = args.out_dir / f"{doc_id}.jsonl"
        print(f"OCR {doc_id} ({pdf_path.name}) using {args.model}...")
        records = ocr_pdf(
            pdf_path,
            out_path,
            meta=row,
            api_key=api_key,
            model=args.model,
            dpi=args.dpi,
            sleep_seconds=args.sleep,
            resume=not args.no_resume,
        )
        corrupted_pages = [
            r["page"]
            for r in records
            if r["stats"]["cmap_post_check"]["is_cmap_corrupted"]
        ]
        print(
            f"OK  {doc_id} | {len(records)}p | "
            f"corrupted_pages_after_ocr={len(corrupted_pages)} -> {out_path}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
