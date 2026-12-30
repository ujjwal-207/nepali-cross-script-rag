"""Automated PDF ToUnicode CMap corruption detector for Devanagari documents.

Detects silent CMap corruption (common in Kalimati, Kokila, and Mangal PDFs
exported from Nepal government/regulatory Word documents) using objective
Unicode Devanagari structural invariants and empirically verified CMap-swap
signatures.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Structurally illegal Unicode Devanagari sequences that indicate CMap/glyph
# reordering corruption (e.g., halanta followed immediately by a vowel matra,
# two consecutive dependent vowel matras, or repeated halanta).
VIRAMA_THEN_MATRA_RE = re.compile(r"\u094d[\u093e-\u094c]")
DOUBLE_MATRA_RE = re.compile(r"[\u093e-\u094c]{2,}")
DOUBLE_VIRAMA_RE = re.compile(r"\u094d{2,}")
SPACE_BEFORE_COMBINING_RE = re.compile(
    r" +[\u0901-\u0903\u093c\u093e-\u094d\u0951-\u0954\u0962-\u0963]"
)
PUA_CHAR_RE = re.compile(r"[\ue000-\uf8ff]")

# Empirically observed Kalimati/Kokila/Mangal CMap corruption tokens in Nepali
# financial/regulatory PDFs (where e.g. त<->ि, वि->वव, दि->द्रद, रि->रर, ज->ख).
# Care is taken to avoid valid Nepali words (e.g. राजिनामा is valid, राजिएको is not).
KNOWN_CMAP_CORRUPT_RE = re.compile(
    r"नियमतवली|ब्यािदर|िरलिा|अनुपाि|यथावि|अन्िगि|वाजणज्य|राजिएक|प्रोत्सावहि|"
    r"अर्नवायि|ववदे|ववद्य|सुववधा|द्रदइ|कररडोर|केन्द्िीय|कायाालय|मुिा|िररदमाफि"
)


@dataclass
class CMapAuditResult:
    """Quantitative Devanagari text quality and CMap corruption metrics."""

    total_chars: int = 0
    devanagari_chars: int = 0
    devanagari_ratio: float = 0.0
    virama_then_matra_count: int = 0
    double_matra_count: int = 0
    double_virama_count: int = 0
    space_before_combining_count: int = 0
    replacement_char_count: int = 0
    pua_char_count: int = 0
    known_corrupt_token_count: int = 0
    structural_error_per_1k: float = 0.0
    corrupt_token_per_1k: float = 0.0
    severity: str = "clean"  # "clean" | "minor_artifacts" | "cmap_corrupted"
    is_cmap_corrupted: bool = False
    examples: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_matches(pattern: re.Pattern[str], text: str, limit: int = 3) -> list[str]:
    samples: list[str] = []
    for match in pattern.finditer(text):
        start = max(0, match.start() - 10)
        end = min(len(text), match.end() + 10)
        snippet = re.sub(r"\s+", " ", text[start:end]).strip()
        samples.append(snippet)
        if len(samples) >= limit:
            break
    return samples


def analyze_text_cmap(text: str) -> CMapAuditResult:
    """Analyze extracted text for Unicode Devanagari CMap corruption."""
    stripped = re.sub(r"\s+", "", text)
    total_chars = len(stripped)
    dev_chars = sum(1 for ch in stripped if "\u0900" <= ch <= "\u097f")
    dev_ratio = round(dev_chars / total_chars, 3) if total_chars else 0.0

    virama_matra = len(VIRAMA_THEN_MATRA_RE.findall(text))
    double_matra = len(DOUBLE_MATRA_RE.findall(text))
    double_virama = len(DOUBLE_VIRAMA_RE.findall(text))
    space_comb = len(SPACE_BEFORE_COMBINING_RE.findall(text))
    replacement = text.count("\ufffd")
    pua = len(PUA_CHAR_RE.findall(text))
    known_corrupt = len(KNOWN_CMAP_CORRUPT_RE.findall(text))

    structural_errors = virama_matra + double_matra + double_virama + replacement
    denom = max(dev_chars, 1)
    structural_per_1k = round((structural_errors * 1000.0) / denom, 2) if dev_chars else 0.0
    corrupt_per_1k = round((known_corrupt * 1000.0) / denom, 2) if dev_chars else 0.0

    # Determine severity using density thresholds so isolated source typos in
    # 450-page Preeti docs (~0.05/1k) are cleanly separated from real CMap
    # corruption (~40+/1k).
    is_corrupted = False
    if dev_chars >= 50 and (
        structural_per_1k >= 5.0
        or corrupt_per_1k >= 2.0
        or (virama_matra >= 10 and structural_per_1k >= 2.0)
    ):
        is_corrupted = True
        severity = "cmap_corrupted"
    elif structural_errors > 0 or space_comb > 0 or pua > 0 or known_corrupt > 0:
        severity = "minor_artifacts"
    else:
        severity = "clean"

    examples: dict[str, list[str]] = {}
    if virama_matra:
        examples["virama_then_matra"] = _sample_matches(VIRAMA_THEN_MATRA_RE, text)
    if double_matra:
        examples["double_matra"] = _sample_matches(DOUBLE_MATRA_RE, text)
    if double_virama:
        examples["double_virama"] = _sample_matches(DOUBLE_VIRAMA_RE, text)
    if space_comb:
        examples["space_before_combining"] = _sample_matches(SPACE_BEFORE_COMBINING_RE, text)
    if known_corrupt:
        examples["known_corrupt_tokens"] = _sample_matches(KNOWN_CMAP_CORRUPT_RE, text)

    return CMapAuditResult(
        total_chars=total_chars,
        devanagari_chars=dev_chars,
        devanagari_ratio=dev_ratio,
        virama_then_matra_count=virama_matra,
        double_matra_count=double_matra,
        double_virama_count=double_virama,
        space_before_combining_count=space_comb,
        replacement_char_count=replacement,
        pua_char_count=pua,
        known_corrupt_token_count=known_corrupt,
        structural_error_per_1k=structural_per_1k,
        corrupt_token_per_1k=corrupt_per_1k,
        severity=severity,
        is_cmap_corrupted=is_corrupted,
        examples=examples,
    )
