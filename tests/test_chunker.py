"""Unit and integration tests for structure-aware chunker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion.chunker import (
    chunk_document,
    clean_document_pages,
    is_cover_or_colophon_page,
    is_toc_page,
    normalize_text,
)
from src.ingestion.cmap_detector import analyze_text_cmap


def test_normalize_text_nfc_and_dot_leaders() -> None:
    raw = "पृष्ठभूमि.......... १\r\n\u200bनेपाल   राष्ट्र\u202fबैंक\nअनुसारक ो सीमा\n९।०(११।५ ( ( ("
    cleaned = normalize_text(raw)
    assert "...." not in cleaned
    assert "\u200b" not in cleaned
    assert "\u202f" not in cleaned
    assert "नेपाल राष्ट्र बैंक" in cleaned
    assert "अनुसारको सीमा" in cleaned
    assert "९।०-११।५ - - -" in cleaned


def test_is_toc_page_does_not_drop_regulatory_schedules_and_catches_list_of_tables() -> None:
    schedule_form = "\n".join(
        [
            "अनुसूची – ५",
            "(विनियम १४ र १५ सँग सम्बन्धित)",
            "सदस्यता दस्तुर तथा नवीकरण शुल्क",
            "नाम : ..............................",
            "ठेगाना : ............................",
            "फोन नं. : ...........................",
            "दस्तखत : ............................",
        ]
    )
    assert is_toc_page(schedule_form) is False

    list_of_tables = "\n".join(
        ["List of Tables"] + [f"Table {i} Macroeconomic Indicator {i}" for i in range(1, 12)]
    )
    assert is_toc_page(list_of_tables) is True


def test_cover_page_and_page_end_and_amendment_subtitle_guards() -> None:
    cover = (
        "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीति\n"
        "नेपाल राष्ट्र बैंक\nकेन्द्रीय कार्यालय\nबालुवाटार, काठमाडौं\n"
        "फोन नं.ः ०१–५७१९६४१\nवेभसाइट: www.nrb.org.np"
    )
    assert is_cover_or_colophon_page(cover) is True

    pages = [
        {
            "doc_id": "test_bylaws",
            "title": "Test Bylaws",
            "source": "NEPSE",
            "language": "ne",
            "year": "2075",
            "page": 1,
            "text": (
                "परिच्छेद–३\n"
                "२ धितोपत्र केन्द्रीय निक्षेप सेवा (पहिलो संशोधन) विनियमावली, २०६९ द्वारा संशोधित\n"
                "१०. धितोपत्र राफसाफ तथा फर्छ्यौट सम्बन्धी व्यवस्था अनुसार प्रत्येक सदस्यले तोकिएको समयमा"
            ),
        },
        {
            "doc_id": "test_bylaws",
            "title": "Test Bylaws",
            "source": "NEPSE",
            "language": "ne",
            "year": "2075",
            "page": 2,
            "text": (
                "रकम तथा धितोपत्र जम्मा गरी राफसाफ प्रक्रिया सम्पन्न गर्नुपर्नेछ र नियामक निकायलाई नियमित विवरण पेश गर्नुपर्नेछ ।"
            ),
        },
    ]
    chunks = chunk_document(pages, min_words=10)
    assert len(chunks) == 1
    assert "द्वारा संशोधित" not in chunks[0]["section"]
    assert chunks[0]["page"] == 1
    assert chunks[0]["page_end"] == 2


def test_is_toc_page_detects_dot_leaders() -> None:
    toc = "\n".join(
        [
            "विषय सूची",
            "पृष्ठभूमि .............................. १",
            "समष्टिगत आर्थिक परिदृश्य ............... २",
            "मौद्रिक उपकरण .......................... ३",
            "भावी मार्गदर्शन ........................ ४",
        ]
    )
    assert is_toc_page(toc) is True
    assert is_toc_page("१. नेपाल राष्ट्र बैंक ऐन, २०५८ बमोजिम मौद्रिक नीति जारी गरिएको छ ।") is False


def test_clean_document_pages_strips_running_headers_and_footers() -> None:
    pages = [
        {
            "page": p,
            "text": (
                f"मौद्रिक नीति । असार २०८३ {p}\n"
                f"१. पृष्ठ {p} को मुख्य नीतिगत व्यवस्था यहाँ उल्लेख गरिएको छ ।\n"
                "केन्द्रीय कार्यालय, बालुवाटार, काठमाडौं, नेपाल\n"
                "फोन नं. : ०१५७१९६४१–, www.nrb.org.np\n"
                f"{p}"
            ),
        }
        for p in range(1, 5)
    ]
    cleaned = clean_document_pages(pages)
    assert len(cleaned) == 4
    for pb in cleaned:
        joined = "\n".join(pb.lines)
        assert "असार २०८३" not in joined
        assert "बालुवाटार" not in joined
        assert "www.nrb.org.np" not in joined
        assert "मुख्य नीतिगत व्यवस्था" in joined


def test_chunk_document_respects_section_boundaries_and_preserves_metadata() -> None:
    pages = [
        {
            "doc_id": "test_act",
            "title": "Test Securities Act",
            "source": "SEBON",
            "language": "ne",
            "year": "2063",
            "page": 1,
            "text": (
                "परिच्छेद–१\nप्रारम्भिक\n"
                "१. संक्षिप्त नाम र प्रारम्भः यो ऐनको नाम धितोपत्र सम्बन्धी ऐन, २०६३ रहेको छ र यो तुरुन्त प्रारम्भ हुनेछ । "
                "यस ऐनमा उल्लेख भएका सबै व्यवस्थाहरू नेपाल भर लागू हुनेछन् ।\n\n"
                "परिच्छेद–२\nबोर्ड सम्बन्धी व्यवस्था\n"
                "३. बोर्डको स्थापनाः पूँजी बजारको विकास गरी धितोपत्रमा लगानी गर्ने लगानीकर्ताहरूको हित संरक्षण गर्न "
                "नेपाल धितोपत्र बोर्डको स्थापना गरिएको छ र बोर्ड एक अविच्छिन्न उत्तराधिकारवाला स्वशासित संस्था हुनेछ ।"
            ),
        }
    ]
    chunks = chunk_document(pages, min_words=10)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "test_act_c001"
    assert chunks[0]["section"] == "परिच्छेद–१ : प्रारम्भिक"
    assert chunks[1]["chunk_id"] == "test_act_c002"
    assert chunks[1]["section"] == "परिच्छेद–२ : बोर्ड सम्बन्धी व्यवस्था"
    # Verify Chapter 1 and Chapter 2 never bleed into each other
    assert "बोर्डको स्थापना" not in chunks[0]["text"]
    assert "संक्षिप्त नाम" not in chunks[1]["text"]


@pytest.mark.skipif(
    not Path("data/processed/chunks.jsonl").exists(),
    reason="Processed chunks.jsonl not generated yet",
)
def test_generated_chunks_jsonl_meets_corpus_invariants() -> None:
    chunks = [
        json.loads(line)
        for line in Path("data/processed/chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 500 <= len(chunks) <= 2000
    chunk_ids = {c["chunk_id"] for c in chunks}
    assert len(chunk_ids) == len(chunks)

    # All 23 corpus docs must be represented
    doc_ids = {c["doc_id"] for c in chunks}
    assert len(doc_ids) == 23

    # All chunks must be non-empty, bounded, and free of CMap corruption
    for c in chunks:
        assert c["word_count"] >= 20
        assert c["word_count"] <= 420
        assert c["section"].strip()
        assert c["page"] >= 1
        assert not analyze_text_cmap(c["text"]).is_cmap_corrupted
