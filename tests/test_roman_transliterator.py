"""Unit tests for deterministic Romanized Nepali -> Devanagari transliterator."""

from __future__ import annotations

from src.retrieval.roman_transliterator import (
    DeterministicRomanTransliterator,
    transliterate_word,
)


def test_core_nepali_phonetic_words() -> None:
    assert transliterate_word("dhitopatra") == "धितोपत्र"
    assert transliterate_word("sadasya") == "सदस्य"
    assert transliterate_word("nepaal") == "नेपाल"
    assert transliterate_word("nepal") == "नेपल"  # inherent-a ambiguity in casual Romanization
    assert transliterate_word("ain") == "ऐन"
    assert transliterate_word("sanstha") == "संस्था"
    assert transliterate_word("karja") == "कर्जा"
    assert transliterate_word("anusar") == "अनुसार"
    assert transliterate_word("kati") == "कति"


def test_pure_vs_glossary_transliteration() -> None:
    pure = DeterministicRomanTransliterator(use_glossary=False)
    gloss = DeterministicRomanTransliterator(use_glossary=True)

    q = "NRB ko monetary policy 2082/83 anusar bank rate kati xa?"
    r_pure = pure.transliterate(q)
    r_gloss = gloss.transliterate(q)

    # Pure phonetic converts script & digits without expanding English acronyms/terms
    assert "२०८२/८३" in r_pure.transliterated_query
    assert "अनुसार" in r_pure.transliterated_query
    assert "कति छ" in r_pure.transliterated_query
    assert "नेपाल राष्ट्र बैंक" not in r_pure.transliterated_query
    assert r_pure.latency_ms < 20.0

    # Glossary mode expands exact SYSTEM_PROMPT terms before phonetic pass
    assert "नेपाल राष्ट्र बैंक" in r_gloss.transliterated_query
    assert "मौद्रिक नीति" in r_gloss.transliterated_query
    assert "बैंकदर" in r_gloss.transliterated_query
    assert "२०८२/८३" in r_gloss.transliterated_query
