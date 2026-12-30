"""Unit and integration tests for the font-aware PDF extractor."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.extract_pdf import (
    FontAwareExtractor,
    LineItem,
    classify_font,
    strip_subset_prefix,
)


def test_strip_subset_prefix() -> None:
    assert strip_subset_prefix("ABCDEE+Preeti") == "Preeti"
    assert strip_subset_prefix("BCDHEE+FontasyHimali") == "FontasyHimali"
    assert strip_subset_prefix("TimesNewRomanPSMT") == "TimesNewRomanPSMT"


def test_classify_font_legacy_vs_unicode_and_english() -> None:
    # Legacy Nepali fonts -> exact npttf2utf map
    assert classify_font("ABCDEE+Preeti") == "Preeti"
    assert classify_font("BCDEEE+PreetiBold") == "Preeti"
    assert classify_font("BCDFEE+Nagarik-Bold") == "Preeti"
    assert classify_font("BCDHEE+FontasyHimali") == "FONTASY_HIMALI_TT"
    assert classify_font("ABCDEE+FONTASYHIMALITTNORMAL") == "FONTASY_HIMALI_TT"
    assert classify_font("XYZABC+FONTASY_ HIMALI_ TT") == "FONTASY_HIMALI_TT"
    assert classify_font("ABCDEE+BishallTTNormal") == "FONTASY_HIMALI_TT"
    assert classify_font("ATNCVO+PCSNEPALINormal") == "PCS NEPALI"
    assert classify_font("ABCDEF+Kantipur") == "Kantipur"

    # English & already-Unicode Devanagari fonts -> None (untouched)
    assert classify_font("BCDEEE+ArialMT") is None
    assert classify_font("ABCDEE+Calibri") is None
    assert classify_font("TimesNewRomanPSMT") is None
    assert classify_font("BCDEEE+Aptos") is None
    assert classify_font("BCDEEE+Mangal") is None
    assert classify_font("BCDFEE+Kokila") is None
    assert classify_font("BCDEEE+Kalimati") is None


def test_mixed_preeti_and_english_digits_on_same_line() -> None:
    extractor = FontAwareExtractor()
    spans = [
        {"font": "BCDEEE+ArialMT", "text": "1. "},
        {"font": "BCDFEE+Preeti", "text": "cfly{s jif{ "},
        {"font": "BCDEEE+Calibri", "text": "2082/83"},
        {"font": "BCDFEE+Preeti", "text": " sf] df}lb|s gLlt"},
    ]
    conv: set[str] = set()
    pres: set[str] = set()
    result = extractor.extract_line_text(spans, conv, pres)

    assert result == "1. आर्थिक वर्ष 2082/83 को मौद्रिक नीति"
    assert "Preeti->Preeti" in conv
    assert "ArialMT" in pres
    assert "Calibri" in pres


def test_split_span_matra_merging() -> None:
    """Split spans in the same legacy font must be merged BEFORE npttf2utf so matras attach."""
    extractor = FontAwareExtractor()
    # 'l' (ि) in span 1 + 'k' (प) in span 2 must become 'पि', NOT 'िप'
    spans = [
        {"font": "BCDFEE+Preeti", "text": "l"},
        {"font": "BCDGEE+Preeti", "text": "wtf]kq"},
    ]
    result = extractor.extract_line_text(spans, set(), set())
    assert result == "धितोपत्र"


def test_fontasy_himali_digits_not_garbled_as_preeti() -> None:
    extractor = FontAwareExtractor()
    spans = [
        {"font": "BCDHEE+FontasyHimali", "text": "1.\t"},
        {"font": "BCDFEE+Preeti", "text": "g]kfn /fi6« a}+s"},
    ]
    result = extractor.extract_line_text(spans, set(), set())
    # Must be Devanagari '१.', NEVER Preeti 'ज्ञ।'
    assert result.startswith("१.")
    assert "ज्ञ" not in result
    assert "नेपाल राष्ट्र बैंक" in result


def test_deduplicate_fake_bold_lines() -> None:
    lines = [
        LineItem(102.4, 85.6, 407.8, 111.6, "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीति", 1),
        LineItem(102.4, 85.6, 407.8, 111.6, "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीति", 1),
        LineItem(282.2, 46.2, 434.9, 59.2, "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीति", 0),
        LineItem(282.2, 42.5, 453.5, 60.8, "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीति 1", 0),
    ]
    kept, deduped = FontAwareExtractor.deduplicate_fake_bold(lines)
    assert deduped == 2
    assert len(kept) == 2
    assert kept[1].text.endswith("1")


@pytest.mark.skipif(
    not Path("data/raw_pdfs/nrb_mp_2082_83_ne.pdf").exists(),
    reason="Real corpus PDF not present",
)
def test_real_nrb_monetary_policy_page_5() -> None:
    import pymupdf

    extractor = FontAwareExtractor()
    with pymupdf.open("data/raw_pdfs/nrb_mp_2082_83_ne.pdf") as doc:
        res = extractor.extract_page(doc[4], page_num=5)

    text = res["text"]
    assert "नेपाल राष्ट्र बैंक ऐन, २०५८" in text
    assert "१. नेपाल राष्ट्र बैंक" in text
    assert "२. आर्थिक वर्ष २०८२/८३" in text
    assert "पृष्ठभूमि\nपृष्ठभूमि" not in text
    assert res["stats"]["devanagari_ratio"] > 0.85
    assert res["stats"]["replacement_chars"] == 0
