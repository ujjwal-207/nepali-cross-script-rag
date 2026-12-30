#!/usr/bin/env python3
"""
Corpus PDF Audit & CMap Corruption Classifier for Nepali Financial / Regulatory PDFs.

Checks each downloaded PDF for:
  1. Valid PDF header & page count (via pdfinfo)
  2. Embedded fonts (via pdffonts) — flags legacy non-Unicode Nepali fonts (Preeti, Kantipur, etc.)
  3. Text extractability (via pdftotext) — flags scanned image PDFs
  4. Unicode Devanagari character ratio vs. ASCII/gibberish
  5. Automated ToUnicode CMap corruption detection (via src.ingestion.cmap_detector)
     so corrupted Kalimati/Kokila/Mangal PDFs are NEVER misclassified as clean!
  6. Prints real extracted text snippets so nothing is assumed.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.cmap_detector import analyze_text_cmap

LEGACY_NEPALI_FONTS = (
    "preeti",
    "kantipur",
    "fontasy",
    "himal",
    "pcs",
    "sagarmatha",
    "ganess",
    "rukmini",
    "ananda",
    "navjeevan",
    "shangrila",
    "kanchan",
    "muna",
    "devnagari",
    "bishall",
    "anuradha",
    "nagarik",
)


def run_cmd(args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(args, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def get_page_count(pdf_path: Path) -> int | None:
    rc, out, _ = run_cmd(["pdfinfo", str(pdf_path)])
    if rc != 0:
        return None
    m = re.search(r"^Pages:\s+(\d+)", out, re.MULTILINE)
    return int(m.group(1)) if m else None


def get_fonts(pdf_path: Path) -> list[str]:
    rc, out, _ = run_cmd(["pdffonts", str(pdf_path)])
    if rc != 0:
        return []
    lines = out.strip().splitlines()
    fonts: list[str] = []
    for line in lines[2:]:  # skip header + separator
        parts = line.split()
        if parts:
            fonts.append(parts[0])
    return sorted(set(fonts))


def extract_text(pdf_path: Path, first_page: int = 1, last_page: int | None = None) -> str:
    cmd = ["pdftotext", "-f", str(first_page)]
    if last_page is not None:
        cmd += ["-l", str(last_page)]
    cmd += [str(pdf_path), "-"]
    rc, out, _ = run_cmd(cmd)
    return out if rc == 0 else ""


def audit_pdf(pdf_path: Path) -> dict:
    size_kb = round(pdf_path.stat().st_size / 1024, 1)
    header = pdf_path.read_bytes()[:8]
    if not header.startswith(b"%PDF-"):
        return {
            "file": pdf_path.name,
            "size_kb": size_kb,
            "status": "INVALID_PDF",
            "header": repr(header),
        }

    pages = get_page_count(pdf_path)
    fonts = get_fonts(pdf_path)
    legacy_fonts = [
        f for f in fonts if any(lf in f.lower() for lf in LEGACY_NEPALI_FONTS)
    ]

    full_text = extract_text(pdf_path)
    stripped = re.sub(r"\s+", "", full_text)
    total_chars = len(stripped)
    chars_per_page = round(total_chars / pages, 1) if pages else 0.0

    devanagari_chars = sum(1 for c in stripped if "\u0900" <= c <= "\u097f")
    ascii_letters = sum(1 for c in stripped if c.isascii() and c.isalpha())
    replacement_chars = stripped.count("\ufffd")

    dev_ratio = round(devanagari_chars / total_chars, 3) if total_chars else 0.0
    ascii_ratio = round(ascii_letters / total_chars, 3) if total_chars else 0.0

    # Run structural Unicode Devanagari CMap corruption check
    cmap = analyze_text_cmap(full_text)

    # Sample from page 2-3 (skipping cover page) if possible
    sample_page = min(3, pages) if pages else 1
    sample_raw = extract_text(pdf_path, first_page=sample_page, last_page=sample_page)
    sample_clean = re.sub(r"\s+", " ", sample_raw).strip()[:400]

    # Classify verdict accurately — check CMap corruption BEFORE declaring clean!
    if total_chars == 0 or chars_per_page < 50:
        verdict = "SCANNED_OR_EMPTY"
    elif legacy_fonts and dev_ratio < 0.1:
        verdict = "LEGACY_PREETI_FONT"
    elif dev_ratio >= 0.4 and cmap.is_cmap_corrupted:
        verdict = "CMAP_CORRUPTED_NEEDS_VISION_OCR"
    elif dev_ratio >= 0.4:
        verdict = "CLEAN_UNICODE_DEVANAGARI"
    elif ascii_ratio >= 0.6 and not legacy_fonts:
        verdict = "CLEAN_ENGLISH"
    else:
        verdict = "MIXED_OR_NEEDS_INSPECTION"

    return {
        "file": pdf_path.name,
        "size_kb": size_kb,
        "pages": pages,
        "chars_per_page": chars_per_page,
        "devanagari_ratio": dev_ratio,
        "ascii_letter_ratio": ascii_ratio,
        "replacement_chars": replacement_chars,
        "legacy_fonts_detected": legacy_fonts,
        "font_sample": fonts[:8],
        "cmap_audit": cmap.to_dict(),
        "verdict": verdict,
        "sample_page": sample_page,
        "sample_text": sample_clean,
    }


def main() -> None:
    pdf_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw_pdfs")
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {pdf_dir}")
        sys.exit(1)

    results = []
    verdict_counts: dict[str, int] = {}
    for pdf in pdfs:
        res = audit_pdf(pdf)
        results.append(res)
        verdict = res.get("verdict") or res.get("status") or "UNKNOWN"
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        print("=" * 80)
        print(f"FILE    : {res['file']} ({res['size_kb']} KB, {res.get('pages')} pages)")
        print(f"VERDICT : {verdict}")
        if "chars_per_page" in res:
            cmap = res["cmap_audit"]
            print(
                f"STATS   : {res['chars_per_page']} chars/pg | "
                f"Devanagari={res['devanagari_ratio']:.1%} | "
                f"ASCII={res['ascii_letter_ratio']:.1%} | "
                f"Broken(\\ufffd)={res['replacement_chars']} | "
                f"CMapErr/1k={cmap['structural_error_per_1k']} | "
                f"CorruptTok/1k={cmap['corrupt_token_per_1k']}"
            )
            print(f"LEGACY  : {res['legacy_fonts_detected']}")
            print(f"FONTS   : {res['font_sample']}")
            if cmap["is_cmap_corrupted"]:
                print(f"CMAP EX : {cmap['examples']}")
            print(f"SAMPLE (p.{res['sample_page']}): {res['sample_text'][:200]}")

    print("\n" + "=" * 80)
    print("SUMMARY VERDICTS:", json.dumps(verdict_counts, indent=2))
    out_json = pdf_dir.parent / "audit_report.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved JSON report to:", out_json)


if __name__ == "__main__":
    main()
