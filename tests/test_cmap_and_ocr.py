"""Unit and integration tests for CMap detection and Vision OCR pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.cmap_detector import analyze_text_cmap
from src.ingestion.extract_pdf import FontAwareExtractor, LineItem
from src.ingestion.vision_ocr import (
    build_page_record,
    call_gemini_vision_ocr,
    clean_ocr_output,
    render_pdf_pages,
)


def test_cmap_detector_flags_kalimati_corruption() -> None:
    corrupted = (
        "मौद्रिक नीति । असार २०८३ ३ मौद्रिक उपकरण १४. ब्यािदर कररडोर अन्िगि का "
        "नीर्िगि दर, स्थायी र्नक्षेप सुववधा दर एवम् बैंकदरलाई यथावि राजिएको छ । "
        "१५. अर्नवायि नगद अनुपाि, वैधार्नक िरलिा अनुपाि एवम् स्थायी िरलिा "
        "सुववधासम्बन्धी ववद्यमान व्यवस्थालाई र्नरन्िरिा द्रदइएको छ ।"
    )
    res = analyze_text_cmap(corrupted)
    assert res.is_cmap_corrupted is True
    assert res.severity == "cmap_corrupted"
    assert res.virama_then_matra_count > 0
    assert res.known_corrupt_token_count > 5
    assert res.structural_error_per_1k >= 5.0


def test_cmap_detector_passes_clean_nepali_and_valid_words() -> None:
    clean = (
        "नेपाल राष्ट्र बैंक ऐन, २०५८ बमोजिम यस बैंकले आफ्नो उद्देश्य हासिल गर्ने गरी "
        "आर्थिक वर्ष २०८३/८४ को मौद्रिक नीति सार्वजनिक गरेको छ । "
        "कार्यकारी प्रमुखले राजिनामा दिएमा सञ्चालक समितिले स्वीकृत गर्नेछ । "
        "ब्याजदर करिडोर अन्तर्गत नीतिगत दर ४.२५ प्रतिशत यथावत् राखिएको छ ।"
    )
    res = analyze_text_cmap(clean)
    assert res.is_cmap_corrupted is False
    assert res.severity == "clean"
    assert res.virama_then_matra_count == 0
    assert res.double_matra_count == 0
    assert res.known_corrupt_token_count == 0


def test_extract_pdf_normalizes_pua_and_space_before_matra() -> None:
    lines = [
        LineItem(0, 0, 100, 12, "\uf0b7 रसुवा बाढीले क्षति ह ुँदा असर परेको छ ।", 0),
        LineItem(0, 20, 100, 32, "१० \uf0b4 ५ = ५० \uf0b2", 1),
    ]
    out = FontAwareExtractor.reconstruct_page_text(lines)
    assert "• रसुवा बाढीले क्षति हुँदा असर परेको छ ।" in out
    assert "१० × ५ = ५०" in out
    assert "\uf0b7" not in out
    assert "\uf0b2" not in out
    assert "ह ुँदा" not in out


def test_clean_ocr_output_strips_markdown_fences() -> None:
    raw = "```text\nनेपाल राष्ट्र बैंक\n\n\nआर्थिक वर्ष २०८३/८४\n```"
    assert clean_ocr_output(raw) == "नेपाल राष्ट्र बैंक\n\nआर्थिक वर्ष २०८३/८४"


def test_build_page_record_schema_matches_extractor() -> None:
    rec = build_page_record(
        meta={
            "doc_id": "nrb_mp_2083_84_ne",
            "title": "Monetary Policy for FY 2083/84 (Full Text, Nepali)",
            "source": "NRB",
            "language": "ne",
            "year": "2083",
        },
        filename="nrb_mp_2083_84_ne.pdf",
        page_num=1,
        text="नेपाल राष्ट्र बैंक\nआर्थिक वर्ष २०८३/८४ को मौद्रिक नीति",
        extraction_method="gemini_vision_ocr",
        ocr_model="gemini-2.5-flash",
    )
    for key in (
        "doc_id",
        "title",
        "source",
        "language",
        "year",
        "filename",
        "page",
        "extraction_method",
        "text",
        "stats",
    ):
        assert key in rec
    assert rec["stats"]["cmap_post_check"]["is_cmap_corrupted"] is False
    assert rec["stats"]["devanagari_ratio"] > 0.8


def test_call_gemini_vision_ocr_retries_on_429(tmp_path: Path) -> None:
    img = tmp_path / "page_0001.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0"}, text="rate limited")
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "नेपाल राष्ट्र बैंक"}]}}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
    }

    with patch("src.ingestion.vision_ocr.requests.post", side_effect=[resp_429, resp_200]) as m_post, \
         patch("src.ingestion.vision_ocr.time.sleep"):
        text, usage = call_gemini_vision_ocr(img, api_key="test-key", max_retries=3)

    assert text == "नेपाल राष्ट्र बैंक"
    assert usage["promptTokenCount"] == 100
    assert m_post.call_count == 2


@pytest.mark.skipif(
    not Path("data/raw_pdfs/nrb_mp_2083_84_ne.pdf").exists(),
    reason="Real corrupted NRB PDF not present",
)
def test_real_corrupted_pdf_detected_and_renderable(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = Path("data/raw_pdfs/nrb_mp_2083_84_ne.pdf")
    with pymupdf.open(pdf_path) as doc:
        raw_text = "\n".join(page.get_text("text") for page in doc)

    audit = analyze_text_cmap(raw_text)
    assert audit.is_cmap_corrupted is True
    assert audit.structural_error_per_1k > 20.0

    rendered = render_pdf_pages(pdf_path, tmp_path, dpi=100, pages=[1])
    assert len(rendered) == 1
    pno, png = rendered[0]
    assert pno == 1
    assert png.exists() and png.stat().st_size > 10_000
