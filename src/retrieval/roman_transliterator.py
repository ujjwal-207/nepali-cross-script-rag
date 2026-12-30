"""Deterministic Rule-Based Romanized Nepali -> Devanagari Transliterator.

Provides a fast (<0.2 ms/query), zero-API-cost, training-free phonetic
transliteration baseline to isolate how much of LLM query normalization's
retrieval gain comes from:
  1. Pure script conversion (Latin phonetic spelling -> Devanagari glyphs), vs.
  2. Static domain terminology lookup (applying the exact same 11-term regulatory
     glossary provided in ``src.retrieval.query_normalizer.SYSTEM_PROMPT``), vs.
  3. Contextual LLM translation of open-vocabulary English code-mixing and
     Nepali orthographic disambiguation (retroflex/dental, sibilants, matras).
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass

# Exact 11-entry regulatory glossary from src/retrieval/query_normalizer.py SYSTEM_PROMPT
# (ordered longest-phrase-first for deterministic non-overlapping substitution).
PROMPT_GLOSSARY_PAIRS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{ pat }\b", flags=re.IGNORECASE), repl)
    for pat, repl in [
        (r"share\s+dhito\s+karja", "शेयर धितो कर्जा"),
        (r"margin\s+lending", "शेयर धितो कर्जा"),
        (r"monetary\s+policy", "मौद्रिक नीति"),
        (r"unified\s+directive(?:s)?", "एकीकृत निर्देशन"),
        (r"policy\s+rate", "नीतिगत दर"),
        (r"bank\s+rate", "बैंकदर"),
        (r"bonus\s+share(?:s)?", "बोनस शेयर"),
        (r"right\s+share(?:s)?", "हकप्रद शेयर"),
        (r"cd\s+ratio", "कर्जा निक्षेप अनुपात"),
        (r"nrb", "नेपाल राष्ट्र बैंक"),
        (r"sebon", "नेपाल धितोपत्र बोर्ड"),
        (r"ipo", "प्राथमिक सार्वजनिक निष्कासन आईपीओ"),
    ]
)

# Closed-class Nepali grammatical particles, postpositions, interrogatives, and
# copulas whose Devanagari spelling fixes known schwa/retroflex/anusvara rules
# (general Nepali grammar only — zero financial/domain vocabulary).
CLOSED_CLASS_NEPALI: dict[str, str] = {
    "ra": "र",
    "wa": "वा",
    "ba": "वा",
    "ma": "मा",
    "ko": "को",
    "ka": "का",
    "ki": "की",
    "le": "ले",
    "lai": "लाई",
    "bata": "बाट",
    "dekhi": "देखि",
    "samma": "सम्म",
    "sanga": "सँग",
    "sangai": "सँगै",
    "bhitra": "भित्र",
    "bahira": "बाहिर",
    "anusar": "अनुसार",
    "antargat": "अन्तर्गत",
    "sambandhi": "सम्बन्धी",
    "sambandhit": "सम्बन्धित",
    "bamojim": "बमोजिम",
    "lagi": "लागि",
    "barema": "बारेमा",
    "chha": "छ",
    "xa": "छ",
    "cha": "छ",
    "chhan": "छन्",
    "xan": "छन्",
    "chhaina": "छैन",
    "xaina": "छैन",
    "ho": "हो",
    "hun": "हुन्",
    "hunchha": "हुन्छ",
    "hunxa": "हुन्छ",
    "huncha": "हुन्छ",
    "hune": "हुने",
    "bhayeko": "भएको",
    "bhaeko": "भएको",
    "bhayama": "भएमा",
    "bhaema": "भएमा",
    "gareko": "गरेको",
    "garema": "गरेमा",
    "garna": "गर्न",
    "garne": "गर्ने",
    "garnu": "गर्नु",
    "parcha": "पर्छ",
    "parchha": "पर्छ",
    "parxa": "पर्छ",
    "parne": "पर्ने",
    "garnuparcha": "गर्नुपर्छ",
    "garnuparchha": "गर्नुपर्छ",
    "garnuparxa": "गर्नुपर्छ",
    "dinuparcha": "दिनुपर्छ",
    "dinuparchha": "दिनुपर्छ",
    "dinuparxa": "दिनुपर्छ",
    "sakcha": "सक्छ",
    "sakchha": "सक्छ",
    "sakxa": "सक्छ",
    "sakchhan": "सक्छन्",
    "mildaina": "मिल्दैन",
    "milcha": "मिल्छ",
    "milchha": "मिल्छ",
    "milxa": "मिल्छ",
    "paincha": "पाइन्छ",
    "paudainan": "पाउँदैनन्",
    "kati": "कति",
    "kun": "कुन",
    "kasle": "कसले",
    "kasari": "कसरी",
    "kahile": "कहिले",
    "kahilesamma": "कहिलेसम्म",
    "ke": "के",
    "ko-ko": "को-को",
    "kun-kun": "कुन-कुन",
    "kasto": "कस्तो",
    "kunai": "कुनै",
    "sabai": "सबै",
    "yadi": "यदि",
    "bhane": "भने",
    "tatha": "तथा",
    "athawa": "अथवा",
    "ani": "अनि",
    "haru": "हरू",
    "harule": "हरूले",
    "aafno": "आफ्नो",
    "afno": "आफ्नो",
}

# Greedy longest-match consonant table for casual Romanized Nepali
CONSONANTS: tuple[tuple[str, str], ...] = (
    ("ksh", "क्ष"),
    ("chh", "छ"),
    ("shr", "श्र"),
    ("gy", "ज्ञ"),
    ("tr", "त्र"),
    ("kh", "ख"),
    ("gh", "घ"),
    ("ng", "ङ"),
    ("ch", "च"),
    ("jh", "झ"),
    ("ny", "ञ"),
    ("th", "थ"),
    ("dh", "ध"),
    ("ph", "फ"),
    ("bh", "भ"),
    ("sh", "श"),
    ("k", "क"),
    ("g", "ग"),
    ("c", "क"),
    ("j", "ज"),
    ("t", "त"),
    ("d", "द"),
    ("n", "न"),
    ("p", "प"),
    ("f", "फ"),
    ("b", "ब"),
    ("v", "व"),
    ("w", "व"),
    ("m", "म"),
    ("y", "य"),
    ("r", "र"),
    ("l", "ल"),
    ("s", "स"),
    ("h", "ह"),
    ("x", "छ"),
    ("z", "ज"),
    ("q", "क"),
)

# Greedy longest-match vowel table: (roman, independent_glyph, dependent_matra)
VOWELS: tuple[tuple[str, str, str], ...] = (
    ("aai", "आई", "ाई"),
    ("aa", "आ", "ा"),
    ("ai", "ऐ", "ै"),
    ("au", "औ", "ौ"),
    ("ou", "औ", "ौ"),
    ("ee", "ई", "ी"),
    ("ii", "ई", "ी"),
    ("oo", "ऊ", "ू"),
    ("uu", "ऊ", "ू"),
    ("a", "अ", ""),
    ("i", "इ", "ि"),
    ("u", "उ", "ु"),
    ("e", "ए", "े"),
    ("o", "ओ", "ो"),
)

ASCII_TO_DEV_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
WORD_SPLIT_RE = re.compile(r"([\u0900-\u097F\u200C\u200D]+|[A-Za-z]+|\d+|\s+|.)")


def _match_prefix(s: str, pos: int, table: tuple[tuple[str, ...], ...]) -> tuple[str, ...] | None:
    for entry in table:
        key = entry[0]
        if s.startswith(key, pos):
            return entry
    return None


def transliterate_word(word: str) -> str:
    """Phonetic Roman -> Devanagari transliteration for a single alphabetic word."""
    if not word or DEVANAGARI_RE.search(word):
        return word

    low = word.lower()
    if low in CLOSED_CLASS_NEPALI:
        return CLOSED_CLASS_NEPALI[low]

    # Common bound Nepali dative/plural/ergative suffixes attached directly to stems
    for suffix, dev_suffix in (
        ("harule", "हरूले"),
        ("haruko", "हरूको"),
        ("harulai", "हरूलाई"),
        ("haruma", "हरूमा"),
        ("haru", "हरू"),
        ("lai", "लाई"),
    ):
        if len(low) > len(suffix) + 2 and low.endswith(suffix):
            stem = low[: -len(suffix)]
            return transliterate_word(stem) + dev_suffix

    out: list[str] = []
    pos = 0
    n = len(low)
    prev_was_consonant = False

    while pos < n:
        # Anusvara rule: 'n' before 's'/'sh' inside a word (e.g. sanstha -> संस्था, sansodhan -> संशोधन)
        if (
            low[pos] == "n"
            and prev_was_consonant is False
            and out
            and (low.startswith("ns", pos) or low.startswith("nsh", pos))
            and pos + 2 < n
        ):
            out.append("ं")
            pos += 1
            continue

        v_entry = _match_prefix(low, pos, VOWELS)
        if v_entry is not None:
            rom_v, indep_v, matra_v = v_entry
            if prev_was_consonant:
                # Word-final single 'a' in multi-syllable casual Nepali:
                # e.g., karja -> कर्जा, sima -> सिमा, suchana -> सुचना, sanstha -> संस्था,
                # except after tr/sy/ksh/gy conjuncts (dhitopatra -> धितोपत्र, sadasya -> सदस्य).
                if (
                    rom_v == "a"
                    and pos + 1 == n
                    and len(low) >= 4
                    and not low.endswith(("tra", "sya", "ksha", "gya", "chha", "parcha", "huncha"))
                ):
                    out.append("ा")
                elif matra_v:
                    out.append(matra_v)
                prev_was_consonant = False
            else:
                out.append(indep_v)
                prev_was_consonant = False
            pos += len(rom_v)
            continue

        c_entry = _match_prefix(low, pos, CONSONANTS)
        if c_entry is not None:
            rom_c, dev_c = c_entry
            if prev_was_consonant:
                out.append("्")
            out.append(dev_c)
            prev_was_consonant = True
            pos += len(rom_c)
            continue

        # Fallback for any non-ASCII character
        out.append(low[pos])
        prev_was_consonant = False
        pos += 1

    # Note: In Nepali Devanagari orthography, word-final bare consonants in Roman
    # (nepal -> नेपाल, ain -> ऐन, bajar -> बजार, din -> दिन) do NOT take halanta (्).
    return unicodedata.normalize("NFC", "".join(out))


@dataclass(frozen=True)
class TransliteratedQueryResult:
    """Result of deterministic Romanized -> Devanagari transliteration."""

    original_query: str
    transliterated_query: str
    use_glossary: bool
    latency_ms: float


class DeterministicRomanTransliterator:
    """Zero-API-cost Romanized Nepali -> Devanagari transliterator."""

    def __init__(self, *, use_glossary: bool = False) -> None:
        self.use_glossary = use_glossary

    @property
    def name(self) -> str:
        return "phonetic_plus_prompt_glossary" if self.use_glossary else "phonetic_pure"

    def transliterate(self, query: str) -> TransliteratedQueryResult:
        t0 = time.perf_counter()
        working = query.strip()
        if self.use_glossary:
            for pattern, repl in PROMPT_GLOSSARY_PAIRS:
                working = pattern.sub(repl, working)

        parts = WORD_SPLIT_RE.findall(working)
        rendered: list[str] = []
        for part in parts:
            if not part:
                continue
            if part.isascii() and part.isalpha():
                rendered.append(transliterate_word(part))
            elif part.isascii() and part.isdigit():
                rendered.append(part.translate(ASCII_TO_DEV_DIGITS))
            else:
                rendered.append(part)

        out = unicodedata.normalize("NFC", "".join(rendered))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TransliteratedQueryResult(
            original_query=query,
            transliterated_query=out,
            use_glossary=self.use_glossary,
            latency_ms=round(latency_ms, 4),
        )
