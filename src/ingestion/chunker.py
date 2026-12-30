#!/usr/bin/env python3
"""
Text Cleaning & Structure-Aware Chunker for Nepali Financial Regulations.

Design principles (empirically grounded across all 23 NRB / SEBON / NEPSE docs):
  1. Unicode NFC normalization, control-char stripping, and dot-leader collapsing.
  2. Per-document automatic running header/footer detection & removal (stripping
     repeated top/bottom page chrome and standalone page numbers while NEVER
     removing structural headings like `परिच्छेद–१`, `अनुसूची–१`, or legal clauses).
  3. Structure-aware segmentation:
       - Hard section boundaries on Chapters (`परिच्छेद`), Schedules (`अनुसूची`),
         NRB Directives (`इ.प्रा.निर्देशन नं.`, `निर्देशन नं.`), and standalone
         Monetary Policy section headings.
       - Never merges text across different major sections.
       - Preserves full section title (including next-line subtitle when a heading
         like `परिच्छेद–२` is followed by `सञ्चालक समिति`) in every chunk's metadata.
       - Splits within sections at clause/article boundaries (`१.`, `२.`, `1.`, `(१)`)
         and paragraph/sentence boundaries (`।`, `.`), with clean boundary-snapped
         word overlap when a section spans multiple chunks.
  4. Token-safe sizing for multilingual bi-encoders (`multilingual-e5-large` 512-token
     ceiling + `BGE-M3` + `BM25`): default target ~260 words (max ~340 words) for
     Devanagari and ~320 words (max ~400 words) for English so chunks are never
     silently truncated by 512-token embedding models.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import statistics
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --- Regex patterns for Nepali & English regulatory document structure ---

PAGE_NUM_ONLY_RE = re.compile(r"^[\(\[\s]*[०-९\d]+[\)\]_\.\-\s]*$")
KHANDA_FOOTER_RE = re.compile(r"^खण्ड\s*[“\"'‘]?[कखगघ][”\"'’]?\s*[०-९\d]+$")
DOT_LEADER_RE = re.compile(r"\.{4,}")

# Protected lines that must NEVER be stripped as running headers/footers
PROTECTED_STRUCTURAL_RE = re.compile(
    r"^(?:परिच्छेद|अनुसूची|इ\.प्रा\.|एकीकृत\s+निर्देशन|निर्देशन\s+नं|विनियम|नियम|दफा|उपविनियम|अध्याय|Chapter|Section|Annex|Schedule)"
)

# Hard section boundaries (Level 1)
CHAPTER_RE = re.compile(r"^परिच्छेद\s*[-–—]?\s*[०-९\d]+(?:\s*[:ः–—-]\s*.+)?$")
SCHEDULE_RE = re.compile(r"^अनुसूची\s*[-–—–]?\s*[०-९\d]+(?:\.[०-९\d]+)*(?:\s*[:ः–—-]\s*.+)?$")
DIRECTIVE_RE = re.compile(
    r"^(?:इ\.प्रा\.|एकीकृत\s+)?निर्देशन\s+नं\.?\s*[०-९\d]+(?:/[०-९\d]+)?(?:\s*[:ः–—-]\s*.+)?$"
)
EN_SECTION_HEADING_RE = re.compile(
    r"^(?:Background|Macroeconomic\b.*|Monetary\b.*|External\s+Sector.*|Fiscal\b.*|"
    r"Financial\s+(?:Sector|Inclusion|Stability).*|Banking\b.*|Payment\s+System.*|"
    r"Regulatory\b.*|Supervisory\b.*|Regulation\s+and\s+Supervision.*|"
    r"Foreign\s+Exchange\b.*|Review\s+of\b.*|Outlook\b.*|Forward\s+Guidance\b.*|"
    r"Annex\s*[-–—]?\s*\d+.*|Chapter\s*[-–—]?\s*\d+.*)$"
)
NE_MP_HEADING_RE = re.compile(
    r"^(?:पृष्ठभूमि|समष्टिगत\s+आर्थिक\s+(?:परिदृश्य|स्थिति.*)|मौद्रिक\s+नीतिको\s+(?:कार्यदिशा|संरचना|कार्यान्वयन.*)|"
    r"मौद्रिक\s+उपकरण|समष्टिगत\s+विवेकशील\s+नियमन.*|वित्तीय\s+क्षेत्र\s+.*|विदेशी\s+विनिमय\s+.*|"
    r"भुक्तानी\s+प्रणाली.*|भावी\s+मार्गदर्शन|नीतिगत\s+व्यवस्था(?:हरू|हरु)?|"
    r"आर्थिक\s+तथा\s+मौद्रिक\s+लक्ष्य.*|विश्व\s+अर्थतन्त्रको\s+स्थिति.*|राष्ट्रिय\s+अर्थतन्त्र.*|"
    r"आर्थिक\s+वृद्धि$|मुद्रास्फीति$|वाह्य\s+क्षेत्र$|सरकारी\s+वित्त$|"
    r"निष्कर्ष|उपसंहार|प्रस्तावना)$"
)
TOC_TITLE_RE = re.compile(
    r"^(?:विषय\s*[-–—]?\s*सूची|Table\s+of\s+Contents|Contents|List\s+of\s+Tables|तालिका\s+सूची)$",
    re.I,
)
TOC_DOT_PAGE_RE = re.compile(r"(?:\.{4,}|।{4,})\s*[०-९\d]{1,4}\s*$")
TABLE_LIST_LINE_RE = re.compile(r"^(?:Table|तालिका)\s*[०-९\d]+\b")
TRAILING_PAGE_NUM_RE = re.compile(r"\s+[०-९\d]{1,4}\s*$")
AMENDMENT_NOTE_RE = re.compile(r"(?:द्वारा\s+स[ं]?शोध|द्वारा\s+थप|संशोधन\))")

# Clause / numbered provision boundaries (Level 2)
CLAUSE_START_RE = re.compile(r"^(?:[०-९\d]+[\.\)]\s+|\([०-९\d]+\)\s+)")

# Sentence boundary splitter for oversized single paragraphs/clauses
SENTENCE_SPLIT_RE = re.compile(r"(?<=[।\.?!])\s+")

# Repeated NRB address / department chrome lines (always page chrome, never regulatory content)
NRB_FOOTER_PATTERNS = (
    re.compile(r"^केन्द्रीय\s+कार्यालय,?\s*बालुवाटार"),
    re.compile(r"^बालुवाटार,\s*काठमाडौं"),
    re.compile(r"^फोन\s+नं\.?\s*[:ः]"),
    re.compile(r"^वेभसाइट\s*[:ः]\s*www\.nrb\.org\.np", re.I),
    re.compile(r"^Phone:\s*[\d\-]+", re.I),
    re.compile(r"^Website:\s*(?:https?://)?www\.nrb\.org\.np/?$", re.I),
    re.compile(r"^Central\s+Office\s+Baluwatar,\s*Kathmandu", re.I),
    re.compile(r"^Baluwatar,\s*Kathmandu", re.I),
    re.compile(r"^बैंक\s+तथा\s+वित्तीय\s+संस्था\s+नियमन\s+विभाग$"),
    re.compile(r"^भुक्तानी\s+प्रणाली\s+विभाग$"),
)

COVER_CHROME_RE = re.compile(
    r"(?:बालुवाटार,\s*काठमाडौं|Baluwatar,\s*Kathmandu|फोन\s+नं\.?\s*[:ः]|वेभसाइट\s*[:ः]\s*www\.nrb\.org\.np|Website:\s*(?:https?://)?www\.nrb\.org\.np)",
    re.I,
)


@dataclass
class PageBlock:
    """Cleaned text of a single PDF page ready for structure-aware chunking."""

    page: int
    lines: list[str]


@dataclass
class StructuralUnit:
    """A coherent paragraph or clause tagged with its section and page span."""

    section: str
    page: int
    page_end: int
    text: str


def normalize_text(text: str) -> str:
    """Normalize Devanagari Unicode (NFC) and clean stray whitespace/control chars."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse long TOC dot leaders ("......") into clean spacing
    text = DOT_LEADER_RE.sub(" ", text)
    # Rejoin stray horizontal space between a Devanagari consonant and a vowel matra
    text = re.sub(r"([\u0915-\u0939\u0958-\u095f])[ \t\xa0\u202f]+([\u093e-\u094c])", r"\1\2", text)
    # Fix Preeti numeric range hyphens rendered as `(` between Devanagari digits (e.g. `९।०(११।५` -> `९।०-११।५`)
    text = re.sub(r"([\u0966-\u096f])\(([\u0966-\u096f])", r"\1-\2", text)
    # Collapse repeated horizontal spaces (including NBSP and narrow NBSP U+202F) per line
    cleaned_lines: list[str] = []
    for ln in text.splitlines():
        s = re.sub(r"[ \t\xa0\u202f]+", " ", ln).strip()
        # Replace standalone Preeti table dash `(` tokens (surrounded by spaces/line edges) with `-`
        if "(" in s and ")" not in s:
            s = re.sub(r"(?:(?<=^)|(?<=\s))\((?=\s|$)", "-", s)
        cleaned_lines.append(s)
    return "\n".join(cleaned_lines).strip()


def _normalize_for_freq(line: str) -> str:
    """Replace digits with <N> so running headers with page numbers match across pages."""
    return re.sub(r"[\d०-९]+", "<N>", line.strip())


def detect_repeated_headers_footers(
    pages: list[dict[str, Any]],
    min_pages: int = 3,
    min_ratio: float = 0.25,
) -> tuple[set[str], set[str]]:
    """Detect repeated top-2 header templates and bottom-2 footer templates per document."""
    n_pages = len(pages)
    if n_pages < min_pages:
        return set(), set()

    top_counts: collections.Counter[str] = collections.Counter()
    bot_counts: collections.Counter[str] = collections.Counter()

    for rec in pages:
        lines = [ln.strip() for ln in normalize_text(rec.get("text", "")).splitlines() if ln.strip()]
        if not lines:
            continue
        seen_top: set[str] = set()
        for ln in lines[:2]:
            if PROTECTED_STRUCTURAL_RE.match(ln) or CLAUSE_START_RE.match(ln):
                continue
            if ln.endswith("।") or ln.endswith("."):
                continue
            key = _normalize_for_freq(ln)
            if key not in seen_top:
                top_counts[key] += 1
                seen_top.add(key)

        seen_bot: set[str] = set()
        for ln in lines[-2:]:
            if PROTECTED_STRUCTURAL_RE.match(ln) or CLAUSE_START_RE.match(ln):
                continue
            # Do not strip legal amendment footnotes ("द्वारा संशोधित" / "द्वारा थप")
            if "द्वारा संशोध" in ln or "द्वारा थप" in ln or "संशोधन)" in ln:
                continue
            key = _normalize_for_freq(ln)
            if key not in seen_bot:
                bot_counts[key] += 1
                seen_bot.add(key)

    threshold = max(min_pages, int(n_pages * min_ratio))
    rep_top = {k for k, v in top_counts.items() if v >= threshold and len(k) <= 120}
    rep_bot = {k for k, v in bot_counts.items() if v >= threshold and len(k) <= 120}
    return rep_top, rep_bot


def is_toc_page(raw_text: str) -> bool:
    """Return True if a page is a Table of Contents or List of Tables (never a regulatory schedule/form)."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return False
    # Never classify a Schedule/Annex or regulatory Form page as a TOC
    head = " ".join(lines[:4])
    if re.search(r"(?:अनुसूची|FORM\s+NO\.)", head, re.I):
        return False
    # True TOC dot-leaders end with a page number (not fill-in-the-blank form dots)
    dot_page_lines = sum(1 for ln in lines if TOC_DOT_PAGE_RE.search(ln))
    if dot_page_lines >= 4:
        return True
    # Explicit TOC / List of Tables heading accompanied by page numbers or dot leaders
    if any(TOC_TITLE_RE.match(ln) for ln in lines[:5]):
        trailing_nums = sum(1 for ln in lines if TRAILING_PAGE_NUM_RE.search(ln))
        table_lines = sum(1 for ln in lines if TABLE_LIST_LINE_RE.match(ln))
        if trailing_nums >= 4 or dot_page_lines >= 2 or table_lines >= 5:
            return True
    # Standalone List of Tables page (e.g. `Table 1 ...`, `तालिका १ ...` listing >= 8 tables)
    table_list_lines = sum(1 for ln in lines if TABLE_LIST_LINE_RE.match(ln))
    if table_list_lines >= 8 and len(lines) <= 45:
        return True
    return False


def is_cover_or_colophon_page(raw_text: str) -> bool:
    """Return True if a page is a pure cover, title, or back-cover address/colophon page."""
    norm = normalize_text(raw_text)
    if not norm:
        return True
    words = norm.split()
    if len(words) > 65:
        return False
    if not COVER_CHROME_RE.search(norm):
        return False
    # If the page has any real regulatory sentence (6+ words ending in `।` or `.`), keep it
    for ln in norm.splitlines():
        s = ln.strip()
        if len(s.split()) >= 6 and s.endswith(("।", ".")):
            return False
    return True


def clean_document_pages(pages: list[dict[str, Any]]) -> list[PageBlock]:
    """Normalize text and strip TOC pages, repeated running headers/footers, and bare page numbers."""
    rep_top, rep_bot = detect_repeated_headers_footers(pages)
    cleaned_pages: list[PageBlock] = []

    for rec in pages:
        page_num = int(rec["page"])
        raw_text = rec.get("text", "")
        if is_toc_page(raw_text) or is_cover_or_colophon_page(raw_text):
            continue
        norm = normalize_text(raw_text)
        raw_lines = norm.splitlines()

        # Trim leading/trailing blank lines
        while raw_lines and not raw_lines[0].strip():
            raw_lines.pop(0)
        while raw_lines and not raw_lines[-1].strip():
            raw_lines.pop()

        if not raw_lines:
            continue

        # Strip top-2 running headers / page numbers
        for _ in range(2):
            if not raw_lines:
                break
            first = raw_lines[0].strip()
            if not first:
                raw_lines.pop(0)
                continue
            if (
                PAGE_NUM_ONLY_RE.match(first)
                or KHANDA_FOOTER_RE.match(first)
                or _normalize_for_freq(first) in rep_top
            ):
                raw_lines.pop(0)
            else:
                break

        # Strip bottom-3 running footers / NRB address / page numbers
        for _ in range(3):
            if not raw_lines:
                break
            last = raw_lines[-1].strip()
            if not last:
                raw_lines.pop()
                continue
            if (
                PAGE_NUM_ONLY_RE.match(last)
                or KHANDA_FOOTER_RE.match(last)
                or _normalize_for_freq(last) in rep_bot
                or any(p.search(last) for p in NRB_FOOTER_PATTERNS)
                or (last == "नेपाल राष्ट्र बैंक" and len(raw_lines) > 3)
            ):
                raw_lines.pop()
            else:
                break

        # Strip any remaining isolated NRB address footer lines or bare TOC headers
        filtered: list[str] = []
        for ln in raw_lines:
            s = ln.strip()
            if s and (
                KHANDA_FOOTER_RE.match(s)
                or TOC_TITLE_RE.match(s)
                or any(p.search(s) for p in NRB_FOOTER_PATTERNS)
            ):
                continue
            filtered.append(s)

        if any(filtered):
            cleaned_pages.append(PageBlock(page=page_num, lines=filtered))

    return cleaned_pages


def _is_major_heading(line: str, language: str, prev_line_continues: bool = False) -> bool:
    """Return True if a standalone line marks a major structural section boundary."""
    s = line.strip()
    if not s or len(s) > 100 or "...." in s:
        return False
    # Structural legal markers (Chapter / Schedule / Directive) always mark boundaries
    if CHAPTER_RE.match(s) or SCHEDULE_RE.match(s) or DIRECTIVE_RE.match(s):
        return True
    # Soft headings must NOT interrupt an unfinished sentence and must be concise
    if prev_line_continues or len(s.split()) > 10 or "," in s:
        return False
    if TRAILING_PAGE_NUM_RE.search(s):
        return False
    if language == "en":
        if EN_SECTION_HEADING_RE.match(s) and not s.endswith("."):
            return True
    else:
        if (
            NE_MP_HEADING_RE.match(s)
            and not s.endswith("।")
            and not re.search(r"(?:को|का|की|मा|ले|र|तथा|वा)$", s)
        ):
            return True
    return False


def _is_short_subtitle(line: str) -> bool:
    """Return True if the line right after `परिच्छेद–२` or `इ.प्रा.निर्देशन नं. १/०८२` is its title."""
    s = line.strip()
    if not s or len(s) > 120:
        return False
    if CLAUSE_START_RE.match(s):
        return False
    if s.endswith("।") or s.endswith("."):
        return False
    if CHAPTER_RE.match(s) or SCHEDULE_RE.match(s) or DIRECTIVE_RE.match(s):
        return False
    if AMENDMENT_NOTE_RE.search(s):
        return False
    return True


def extract_structural_units(
    cleaned_pages: list[PageBlock],
    doc_title: str,
    language: str,
) -> list[StructuralUnit]:
    """Parse cleaned pages into ordered (section, page, page_end, text) units."""
    current_section = doc_title
    units: list[StructuralUnit] = []
    buf_lines: list[str] = []
    buf_page: int | None = None
    buf_page_end: int | None = None

    def flush_buf() -> None:
        nonlocal buf_lines, buf_page, buf_page_end
        text = "\n".join(buf_lines).strip()
        if text and buf_page is not None:
            units.append(
                StructuralUnit(
                    section=current_section,
                    page=buf_page,
                    page_end=buf_page_end if buf_page_end is not None else buf_page,
                    text=text,
                )
            )
        buf_lines = []
        buf_page = None
        buf_page_end = None

    for pblock in cleaned_pages:
        lines = pblock.lines
        i = 0
        while i < len(lines):
            ln = lines[i].strip()
            if not ln:
                flush_buf()
                i += 1
                continue

            prev_continues = bool(buf_lines) and not buf_lines[-1].endswith(("।", ".", "?", "!", ":", "ः"))
            if _is_major_heading(ln, language, prev_line_continues=prev_continues):
                flush_buf()
                heading = ln
                # Combine `परिच्छेद–२` + next-line title `सञ्चालक समिति` into one clean section label
                # ONLY for structural Chapter/Schedule/Directive markers (never greedily absorb body lines)
                if CHAPTER_RE.match(ln) or SCHEDULE_RE.match(ln) or DIRECTIVE_RE.match(ln):
                    j = i + 1
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    if j < len(lines) and _is_short_subtitle(lines[j]):
                        heading = f"{heading} : {lines[j].strip()}"
                        i = j + 1
                    else:
                        i += 1
                else:
                    i += 1
                current_section = heading
                # Include heading at the start of the section's first unit
                buf_page = pblock.page
                buf_page_end = pblock.page
                buf_lines.append(heading)
                continue

            # Start a fresh unit at numbered clauses so chunker prefers clause boundaries
            if CLAUSE_START_RE.match(ln) and buf_lines:
                # Keep section heading attached to its first clause
                if len(buf_lines) == 1 and buf_lines[0] == current_section:
                    buf_lines.append(ln)
                    buf_page_end = pblock.page
                else:
                    flush_buf()
                    buf_page = pblock.page
                    buf_page_end = pblock.page
                    buf_lines.append(ln)
                i += 1
                continue

            if buf_page is None:
                buf_page = pblock.page
            buf_page_end = pblock.page
            buf_lines.append(ln)
            i += 1

        # End of page: keep paragraph flowing across page break ONLY if last line
        # doesn't end a sentence; otherwise flush cleanly.
        if buf_lines and buf_lines[-1].endswith(("।", ".", "?", "!")):
            flush_buf()

    flush_buf()
    return units


def _word_count(text: str) -> int:
    return len(text.split())


def _split_oversized_unit(
    unit: StructuralUnit,
    max_words: int,
    overlap_words: int,
) -> list[StructuralUnit]:
    """Split an oversized single unit along sentence/line boundaries with clean overlap."""
    if _word_count(unit.text) <= max_words:
        return [unit]

    # Split first by lines, then by sentences for very long single lines
    segments: list[str] = []
    for raw_ln in unit.text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if _word_count(ln) <= max_words:
            segments.append(ln)
        else:
            for sent in SENTENCE_SPLIT_RE.split(ln):
                sent = sent.strip()
                if not sent:
                    continue
                if _word_count(sent) <= max_words:
                    segments.append(sent)
                else:
                    # Hard word-window fallback for giant tables/lists with no punctuation
                    words = sent.split()
                    step = max(1, max_words - overlap_words)
                    for start in range(0, len(words), step):
                        segments.append(" ".join(words[start : start + max_words]))

    out: list[StructuralUnit] = []
    cur: list[str] = []
    cur_words = 0

    for seg in segments:
        w = _word_count(seg)
        if cur and cur_words + w > max_words:
            out.append(
                StructuralUnit(
                    section=unit.section,
                    page=unit.page,
                    page_end=unit.page_end,
                    text="\n".join(cur),
                )
            )
            # Build boundary-snapped overlap tail
            tail: list[str] = []
            tail_w = 0
            for prev_seg in reversed(cur):
                pw = _word_count(prev_seg)
                if tail and tail_w + pw > overlap_words:
                    break
                if pw <= overlap_words or not tail:
                    tail.insert(0, prev_seg)
                    tail_w += pw
                if tail_w >= overlap_words:
                    break
            cur = tail
            cur_words = tail_w

        cur.append(seg)
        cur_words += w

    if cur:
        out.append(
            StructuralUnit(
                section=unit.section,
                page=unit.page,
                page_end=unit.page_end,
                text="\n".join(cur),
            )
        )

    return out


def chunk_document(
    pages: list[dict[str, Any]],
    *,
    target_words_ne: int = 260,
    max_words_ne: int = 340,
    target_words_en: int = 320,
    max_words_en: int = 400,
    min_words: int = 40,
    overlap_words: int = 40,
) -> list[dict[str, Any]]:
    """Clean and structure-aware chunk a single extracted document JSONL."""
    if not pages:
        return []

    first = pages[0]
    doc_id = first["doc_id"]
    title = first.get("title", doc_id)
    source = first.get("source", "UNKNOWN")
    language = first.get("language", "ne")
    year = first.get("year", "")

    target_words = target_words_en if language == "en" else target_words_ne
    max_words = max_words_en if language == "en" else max_words_ne

    cleaned_pages = clean_document_pages(pages)
    raw_units = extract_structural_units(cleaned_pages, doc_title=title, language=language)

    # Break any oversized single unit (e.g., long schedule or directive clause)
    units: list[StructuralUnit] = []
    for u in raw_units:
        units.extend(_split_oversized_unit(u, max_words=max_words, overlap_words=overlap_words))

    # Group units into chunks while NEVER crossing a section boundary
    raw_chunks: list[dict[str, Any]] = []
    cur_units: list[StructuralUnit] = []
    cur_words = 0
    cur_section: str | None = None

    def emit_chunk(unit_list: list[StructuralUnit]) -> None:
        if not unit_list:
            return
        text = "\n\n".join(u.text for u in unit_list).strip()
        wc = _word_count(text)
        if wc == 0:
            return
        pages_start = [u.page for u in unit_list]
        pages_end = [u.page_end for u in unit_list]
        raw_chunks.append(
            {
                "section": unit_list[0].section,
                "page": min(pages_start),
                "page_end": max(pages_end),
                "text": text,
                "word_count": wc,
                "char_count": len(text),
            }
        )

    for u in units:
        uw = _word_count(u.text)

        # Hard flush on section change
        if cur_units and u.section != cur_section:
            emit_chunk(cur_units)
            cur_units = []
            cur_words = 0

        # Flush if adding this unit exceeds max_words (or exceeds target_words when already substantial)
        if cur_units and (cur_words + uw > max_words or (cur_words >= target_words and cur_words + uw > target_words + 40)):
            emit_chunk(cur_units)
            # Carry over boundary-snapped overlap within the SAME section
            overlap_buf: list[StructuralUnit] = []
            ov_words = 0
            for prev_u in reversed(cur_units):
                pw = _word_count(prev_u.text)
                if ov_words + pw <= overlap_words:
                    overlap_buf.insert(0, prev_u)
                    ov_words += pw
                else:
                    break
            cur_units = overlap_buf
            cur_words = ov_words

        cur_section = u.section
        cur_units.append(u)
        cur_words += uw

    emit_chunk(cur_units)

    # Merge tiny trailing chunks (< min_words) into the previous chunk ONLY if
    # they share the same section and merging stays within max_words + 60.
    merged: list[dict[str, Any]] = []
    for ch in raw_chunks:
        if (
            merged
            and ch["word_count"] < min_words
            and merged[-1]["section"] == ch["section"]
            and merged[-1]["word_count"] + ch["word_count"] <= max_words + 60
        ):
            prev = merged[-1]
            prev["text"] = f"{prev['text']}\n\n{ch['text']}".strip()
            prev["page_end"] = max(prev["page_end"], ch["page_end"])
            prev["word_count"] = _word_count(prev["text"])
            prev["char_count"] = len(prev["text"])
        else:
            merged.append(ch)

    # Drop degenerate cover-only / stub chunks (< 20 words) and exact within-doc duplicates
    final_chunks: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for ch in merged:
        if ch["word_count"] < 20:
            continue
        norm_key = re.sub(r"\s+", " ", ch["text"]).strip()
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)
        idx = len(final_chunks)
        final_chunks.append(
            {
                "chunk_id": f"{doc_id}_c{idx + 1:03d}",
                "doc_id": doc_id,
                "title": title,
                "source": source,
                "language": language,
                "year": year,
                "page": ch["page"],
                "page_end": ch["page_end"],
                "section": ch["section"],
                "word_count": ch["word_count"],
                "char_count": ch["char_count"],
                "text": ch["text"],
            }
        )

    return final_chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Structure-aware chunker for Nepali financial corpus.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--extracted-dir", type=Path, default=Path("data/processed/extracted"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--target-words-ne", type=int, default=260)
    parser.add_argument("--max-words-ne", type=int, default=340)
    parser.add_argument("--target-words-en", type=int, default=320)
    parser.add_argument("--max-words-en", type=int, default=400)
    parser.add_argument("--min-words", type=int, default=40)
    parser.add_argument("--overlap-words", type=int, default=40)
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    all_chunks: list[dict[str, Any]] = []
    doc_stats: list[dict[str, Any]] = []

    for row in rows:
        doc_id = row["doc_id"]
        in_path = args.extracted_dir / f"{doc_id}.jsonl"
        if not in_path.exists():
            print(f"ERROR: missing extracted JSONL {in_path}", file=sys.stderr)
            return 1
        pages = [
            json.loads(line)
            for line in in_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chunks = chunk_document(
            pages,
            target_words_ne=args.target_words_ne,
            max_words_ne=args.max_words_ne,
            target_words_en=args.target_words_en,
            max_words_en=args.max_words_en,
            min_words=args.min_words,
            overlap_words=args.overlap_words,
        )
        all_chunks.extend(chunks)
        wcs = [c["word_count"] for c in chunks]
        n_sections = len({c["section"] for c in chunks})
        doc_stats.append(
            {
                "doc_id": doc_id,
                "source": row["source"],
                "language": row["language"],
                "chunks": len(chunks),
                "sections": n_sections,
                "min_words": min(wcs) if wcs else 0,
                "median_words": int(statistics.median(wcs)) if wcs else 0,
                "max_words": max(wcs) if wcs else 0,
            }
        )
        print(
            f"OK {doc_id:<42} | {row['source']:<5} | {len(chunks):>4} chunks | "
            f"{n_sections:>3} secs | words min/med/max = "
            f"{min(wcs) if wcs else 0:>3}/{int(statistics.median(wcs)) if wcs else 0:>3}/{max(wcs) if wcs else 0:>3}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    all_wcs = [c["word_count"] for c in all_chunks]
    summary = {
        "total_docs": len(rows),
        "total_chunks": len(all_chunks),
        "unique_chunk_ids": len({c["chunk_id"] for c in all_chunks}),
        "total_words": sum(all_wcs),
        "min_words": min(all_wcs) if all_wcs else 0,
        "p10_words": sorted(all_wcs)[int(0.10 * len(all_wcs))] if all_wcs else 0,
        "median_words": int(statistics.median(all_wcs)) if all_wcs else 0,
        "p90_words": sorted(all_wcs)[int(0.90 * len(all_wcs))] if all_wcs else 0,
        "max_words": max(all_wcs) if all_wcs else 0,
        "by_source": dict(collections.Counter(c["source"] for c in all_chunks)),
        "by_language": dict(collections.Counter(c["language"] for c in all_chunks)),
        "documents": doc_stats,
    }
    stats_path = args.out.parent / "chunking_report.json"
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(
        f"TOTAL: {summary['total_chunks']} chunks across {summary['total_docs']} docs | "
        f"words min/p10/med/p90/max = "
        f"{summary['min_words']}/{summary['p10_words']}/{summary['median_words']}/"
        f"{summary['p90_words']}/{summary['max_words']}"
    )
    print(f"By source  : {summary['by_source']}")
    print(f"By language: {summary['by_language']}")
    print(f"Saved chunks: {args.out}")
    print(f"Saved report: {stats_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
