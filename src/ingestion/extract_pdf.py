#!/usr/bin/env python3
"""
Font-aware PDF text extractor for Nepali financial & regulatory documents.

Uses PyMuPDF (`page.get_text("dict", sort=True)`) to inspect every text span's
font individually:
  - Converts ONLY legacy non-Unicode Nepali TTF fonts using their exact
    `npttf2utf` mapping table (`Preeti`, `FONTASY_HIMALI_TT`, `PCS NEPALI`,
    `Kantipur`).
  - Leaves English/ASCII fonts (`Arial`, `Calibri`, `TimesNewRoman`, `Aptos`,
    etc.) and already-Unicode Devanagari fonts (`Mangal`, `Kokila`, `Kalimati`,
    `NirmalaUI`) completely untouched.
  - Merges adjacent spans of the same legacy font family before conversion so
    split-span Devanagari matras (e.g., `l` + `k` -> `पि`) never break.
  - Deduplicates Word/PDF fake-bold overprinted lines drawn at the same (x, y)
    coordinates and rejoins same-row paragraph numbers with their body text.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import npttf2utf
import pymupdf

SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")

# Exact normalized-font-key -> npttf2utf map name.
# Verified empirically against all 23 PDFs in data/raw_pdfs/.
LEGACY_FONT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^preeti", re.I), "Preeti"),
    (re.compile(r"^nagarik", re.I), "Preeti"),
    (re.compile(r"^sama$", re.I), "Preeti"),
    (re.compile(r"^kantipur", re.I), "Kantipur"),
    (re.compile(r"^fontasy[\s_]*himali", re.I), "FONTASY_HIMALI_TT"),
    (re.compile(r"^himal", re.I), "FONTASY_HIMALI_TT"),
    (re.compile(r"^bishall", re.I), "FONTASY_HIMALI_TT"),
    (re.compile(r"^anuradha", re.I), "FONTASY_HIMALI_TT"),
    (re.compile(r"^pcs[\s_]*nepali", re.I), "PCS NEPALI"),
    (re.compile(r"^sagarmatha", re.I), "Sagarmatha"),
]

# Known CMap-corrupted PDFs that must be routed to Vision OCR rather than
# trusted from PyMuPDF's ToUnicode table.
DEFAULT_SKIP_CMAP_CORRUPTED = {"nrb_mp_2083_84_ne"}


@dataclass
class LineItem:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_idx: int


def strip_subset_prefix(font_name: str) -> str:
    return SUBSET_PREFIX_RE.sub("", font_name or "").strip()


def classify_font(font_name: str) -> str | None:
    """Return the exact `npttf2utf` map name for legacy Nepali fonts, else None."""
    clean = strip_subset_prefix(font_name)
    for pattern, map_name in LEGACY_FONT_PATTERNS:
        if pattern.search(clean):
            return map_name
    return None


class FontAwareExtractor:
    """Span-level, font-aware PDF extractor backed by PyMuPDF + npttf2utf."""

    def __init__(self, map_json_path: Path | None = None) -> None:
        if map_json_path is None:
            map_json_path = Path(npttf2utf.__file__).parent / "map.json"
        self.mapper = npttf2utf.FontMapper(str(map_json_path))

    def convert_span_group(self, text: str, map_name: str | None) -> str:
        if not text:
            return ""
        if map_name is None:
            return text
        # Preserve leading/trailing whitespace & tabs cleanly around conversion
        converted = self.mapper.map_to_unicode(text, from_font=map_name)
        if map_name in ("FONTASY_HIMALI_TT", "PCS NEPALI"):
            # In FontasyHimali/PCS, ASCII '.' maps to Devanagari danda '।',
            # which turns list markers like "1.\t" into "१।\t". Restore '.'.
            converted = re.sub(r"^(\s*[०-९]+)।(?=\s|$)", r"\1.", converted)
        return converted

    def extract_line_text(
        self,
        spans: list[dict[str, Any]],
        fonts_converted: set[str],
        fonts_preserved: set[str],
    ) -> str:
        """Merge consecutive spans sharing the same conversion map, then convert."""
        if not spans:
            return ""

        grouped: list[tuple[str | None, list[str]]] = []
        for span in spans:
            raw_text = span.get("text", "")
            if not raw_text:
                continue
            font_clean = strip_subset_prefix(span.get("font", ""))
            map_name = classify_font(font_clean)
            if raw_text.strip():
                if map_name is not None:
                    fonts_converted.add(f"{font_clean}->{map_name}")
                else:
                    fonts_preserved.add(font_clean)

            # Whitespace-only spans inherit the previous group's map when possible
            # so spaces inside a Preeti sentence don't fragment conversion runs.
            if not raw_text.strip() and grouped:
                grouped[-1][1].append(raw_text)
            elif grouped and grouped[-1][0] == map_name:
                grouped[-1][1].append(raw_text)
            else:
                grouped.append((map_name, [raw_text]))

        parts = [
            self.convert_span_group("".join(chunks), map_name)
            for map_name, chunks in grouped
        ]
        return "".join(parts)

    @staticmethod
    def deduplicate_fake_bold(lines: list[LineItem]) -> tuple[list[LineItem], int]:
        """
        Remove Word/PDF fake-bold overprinted lines drawn at virtually identical
        (x0, y0) coordinates where the text is identical or a strict prefix of
        the overlapping line.
        """
        if not lines:
            return [], 0

        kept: list[LineItem] = []
        deduped = 0

        for item in lines:
            norm = re.sub(r"\s+", " ", item.text).strip()
            if not norm:
                continue

            is_dup = False
            for idx in range(len(kept) - 1, max(-1, len(kept) - 6), -1):
                prev = kept[idx]
                if abs(item.y0 - prev.y0) <= 5.0 and abs(item.x0 - prev.x0) <= 5.0:
                    prev_norm = re.sub(r"\s+", " ", prev.text).strip()
                    if norm == prev_norm:
                        is_dup = True
                        deduped += 1
                        break
                    # Keep the longer line if one is a strict prefix (e.g., header + page no)
                    if norm.startswith(prev_norm):
                        kept[idx] = item
                        is_dup = True
                        deduped += 1
                        break
                    if prev_norm.startswith(norm):
                        is_dup = True
                        deduped += 1
                        break
            if not is_dup:
                kept.append(item)

        return kept, deduped

    @staticmethod
    def reconstruct_page_text(lines: list[LineItem]) -> str:
        """
        Reconstruct readable paragraphs from deduplicated lines:
          - Joins fragments on the same visual row (e.g., '१.' + body text)
            with a single space.
          - Inserts blank lines between distinct PDF text blocks when vertical
            spacing indicates a paragraph break.
        """
        if not lines:
            return ""

        out_lines: list[str] = []
        prev: LineItem | None = None

        for item in lines:
            clean = re.sub(r"[\t\u2003\u2002\xa0]+", " ", item.text)
            clean = re.sub(r" {2,}", " ", clean).strip()
            if not clean:
                continue

            if prev is None:
                out_lines.append(clean)
            else:
                prev_cy = 0.5 * (prev.y0 + prev.y1)
                curr_cy = 0.5 * (item.y0 + item.y1)
                same_row = abs(curr_cy - prev_cy) <= 4.5 and item.x0 >= prev.x1 - 2.0
                if same_row:
                    out_lines[-1] = f"{out_lines[-1]} {clean}"
                else:
                    # Insert a blank line on clear paragraph/block break
                    v_gap = item.y0 - prev.y1
                    if item.block_idx != prev.block_idx and v_gap > 6.0:
                        out_lines.append("")
                    out_lines.append(clean)
            prev = item

        text = "\n".join(out_lines)
        # Normalize Symbol/Wingdings PUA bullet/operator glyphs cleanly
        text = text.replace("\uf0b7", "•").replace("\uf0b4", "×")
        text = re.sub(r"[\ue000-\uf8ff]+", " ", text)
        # Rejoin stray spaces inserted before Devanagari combining marks (e.g. 'ह ुँदा' -> 'हुँदा')
        text = re.sub(
            r" +([\u0901-\u0903\u093c\u093e-\u094d\u0951-\u0954\u0962-\u0963])",
            r"\1",
            text,
        )
        # Normalize to NFC Devanagari Unicode and strip stray control chars
        text = unicodedata.normalize("NFC", text)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r" {2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def extract_page(self, page: pymupdf.Page, page_num: int) -> dict[str, Any]:
        fonts_converted: set[str] = set()
        fonts_preserved: set[str] = set()
        raw_lines: list[LineItem] = []

        page_dict = page.get_text("dict", sort=True)
        for block_idx, block in enumerate(page_dict.get("blocks", [])):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                x0, y0, x1, y1 = line["bbox"]
                text = self.extract_line_text(
                    line.get("spans", []),
                    fonts_converted=fonts_converted,
                    fonts_preserved=fonts_preserved,
                )
                if text.strip():
                    raw_lines.append(
                        LineItem(x0=x0, y0=y0, x1=x1, y1=y1, text=text, block_idx=block_idx)
                    )

        deduped_lines, dedup_count = self.deduplicate_fake_bold(raw_lines)
        page_text = self.reconstruct_page_text(deduped_lines)

        stripped = re.sub(r"\s+", "", page_text)
        total_chars = len(stripped)
        dev_chars = sum(1 for c in stripped if "\u0900" <= c <= "\u097f")
        ascii_letters = sum(1 for c in stripped if c.isascii() and c.isalpha())

        return {
            "page": page_num,
            "text": page_text,
            "stats": {
                "chars": total_chars,
                "devanagari_ratio": round(dev_chars / total_chars, 3) if total_chars else 0.0,
                "ascii_letter_ratio": round(ascii_letters / total_chars, 3) if total_chars else 0.0,
                "replacement_chars": page_text.count("\ufffd"),
                "deduped_fake_bold_lines": dedup_count,
                "fonts_converted": sorted(fonts_converted),
                "fonts_preserved": sorted(fonts_preserved),
            },
        }

    def extract_pdf(self, pdf_path: Path, meta: dict[str, str] | None = None) -> list[dict[str, Any]]:
        meta = meta or {}
        records: list[dict[str, Any]] = []
        with pymupdf.open(pdf_path) as doc:
            for page_idx, page in enumerate(doc, start=1):
                res = self.extract_page(page, page_num=page_idx)
                method = (
                    "pymupdf_font_aware_npttf2utf"
                    if res["stats"]["fonts_converted"]
                    else "pymupdf_unicode_direct"
                )
                records.append(
                    {
                        "doc_id": meta.get("doc_id", pdf_path.stem),
                        "title": meta.get("title", pdf_path.stem),
                        "source": meta.get("source", "UNKNOWN"),
                        "language": meta.get("language", "unknown"),
                        "year": meta.get("year", ""),
                        "filename": pdf_path.name,
                        "page": res["page"],
                        "extraction_method": method,
                        "text": res["text"],
                        "stats": res["stats"],
                    }
                )
        return records


def save_jsonl(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize_doc(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_chars = sum(r["stats"]["chars"] for r in records)
    dev_weighted = sum(r["stats"]["chars"] * r["stats"]["devanagari_ratio"] for r in records)
    ascii_weighted = sum(r["stats"]["chars"] * r["stats"]["ascii_letter_ratio"] for r in records)
    replacement_chars = sum(r["stats"]["replacement_chars"] for r in records)
    deduped = sum(r["stats"]["deduped_fake_bold_lines"] for r in records)
    fonts_conv = sorted({f for r in records for f in r["stats"]["fonts_converted"]})
    fonts_pres = sorted({f for r in records for f in r["stats"]["fonts_preserved"]})
    return {
        "doc_id": records[0]["doc_id"] if records else "",
        "source": records[0]["source"] if records else "",
        "language": records[0]["language"] if records else "",
        "pages": len(records),
        "total_chars": total_chars,
        "devanagari_ratio": round(dev_weighted / total_chars, 3) if total_chars else 0.0,
        "ascii_letter_ratio": round(ascii_weighted / total_chars, 3) if total_chars else 0.0,
        "replacement_chars": replacement_chars,
        "deduped_fake_bold_lines": deduped,
        "fonts_converted": fonts_conv,
        "fonts_preserved": fonts_pres,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Font-aware PDF extractor for Nepali financial PDFs.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_pdfs"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/extracted"))
    parser.add_argument("--pdf", type=Path, help="Extract a single PDF instead of the manifest")
    parser.add_argument("--source", choices=["NRB", "SEBON", "NEPSE"], help="Filter manifest by source")
    parser.add_argument(
        "--include-cmap-corrupted",
        action="store_true",
        help="Also run on known CMap-corrupted PDFs (normally reserved for Vision OCR)",
    )
    args = parser.parse_args()

    extractor = FontAwareExtractor()

    if args.pdf:
        records = extractor.extract_pdf(args.pdf)
        out_path = args.out_dir / f"{args.pdf.stem}.jsonl"
        save_jsonl(records, out_path)
        summary = summarize_doc(records)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"Saved: {out_path}")
        return 0

    with args.manifest.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if args.source:
        rows = [r for r in rows if r["source"] == args.source]

    report = []
    skipped = []

    for row in rows:
        doc_id = row["doc_id"]
        if not args.include_cmap_corrupted and doc_id in DEFAULT_SKIP_CMAP_CORRUPTED:
            print(f"SKIP {doc_id:<42} (flagged for Vision OCR due to CMap corruption)")
            skipped.append(doc_id)
            continue

        pdf_path = args.raw_dir / row["filename"]
        if not pdf_path.exists():
            print(f"ERROR: missing PDF {pdf_path}", file=sys.stderr)
            return 1

        records = extractor.extract_pdf(pdf_path, meta=row)
        out_path = args.out_dir / f"{doc_id}.jsonl"
        save_jsonl(records, out_path)

        s = summarize_doc(records)
        report.append(s)
        print(
            f"OK   {doc_id:<42} | {s['source']:<5} | {s['pages']:>3}p | "
            f"Dev={s['devanagari_ratio']:>5.1%} | ASCII={s['ascii_letter_ratio']:>5.1%} | "
            f"Dedup={s['deduped_fake_bold_lines']:>3} | Conv={len(s['fonts_converted'])}"
        )

    report_path = args.out_dir / "extraction_report.json"
    report_path.write_text(
        json.dumps({"extracted": report, "skipped_for_vision_ocr": skipped}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nExtracted {len(report)} docs (skipped {len(skipped)} for Vision OCR). Report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
