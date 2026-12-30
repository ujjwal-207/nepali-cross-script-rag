#!/usr/bin/env python3
"""
Corpus Statistical Inspector & Anomaly Auditor.

Inspects `data/processed/chunks.jsonl` comprehensively:
  1. Corpus-level & per-source/per-language statistics (docs, chunks, words,
     chars, vocabulary size, Devanagari/ASCII token breakdown, length percentiles).
  2. Exhaustive anomaly scan across ALL chunks (not just a sample):
       - Leftover running headers/footers or NRB address lines
       - Leftover TOC dot-leaders or TOC-like page-number lists
       - Exact duplicate chunk texts
       - CMap corruption, replacement chars, PUA chars, space-before-matra
       - Tiny (<40w) or oversized (>380w) chunks
       - Residual non-NFC Unicode strings
  3. Prints 10 reproducible stratified random chunks (default `--seed 42`) for
     human visual inspection.
  4. Writes full JSON report to `data/processed/corpus_inspection_report.json`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.cmap_detector import analyze_text_cmap

TOKEN_RE = re.compile(r"[\u0900-\u097f]+|[A-Za-z0-9]+(?:[./-][A-Za-z0-9]+)*")
HEADER_FOOTER_LEAK_RE = re.compile(
    r"(?:^केन्द्रीय\s+कार्यालय,?\s*बालुवाटार|^बालुवाटार,\s*काठमाडौं|"
    r"^Baluwatar,\s*Kathmandu|^फोन\s+नं\.?\s*[:ः]|^वेभसाइट\s*[:ः]\s*www\.nrb\.org\.np|"
    r"^Website:\s*(?:https?://)?www\.nrb\.org\.np/?$|^Phone:\s*[\d\-]+$|"
    r"^खण्ड\s*[“\"'‘]?[कखगघ][”\"'’]?\s*[०-९\d]+$|"
    r"Monetary\s+Policy\s+for\s+2025/26\s+\d+|मौद्रिक\s+नीति\s*।\s*असार\s*२०८३|"
    r"^बैंक\s+तथा\s+वित्तीय\s+संस्था\s+नियमन\s+विभाग$|^भुक्तानी\s+प्रणाली\s+विभाग$)",
    re.I | re.M,
)
DOT_LEADER_LEAK_RE = re.compile(r"\.{4,}")
TOC_LINE_RE = re.compile(r".+\s+[०-९\d]{1,3}$")
TABLE_LIST_LINE_RE = re.compile(r"^(?:Table|तालिका)\s*[०-९\d]+\b")
SPACE_BEFORE_MATRA_RE = re.compile(r"[\u0915-\u0939\u0958-\u095f][ \t]+[\u093e-\u094c]")
STANDALONE_PREETI_DASH_RE = re.compile(r"(?:^|\s)\((?=\s|$)")
BAD_SECTION_RE = re.compile(r"(?:द्वारा\s+स[ं]?शोध|द्वारा\s+थप|संशोधन\))")


def percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def inspect_corpus(
    chunks_path: Path,
    extracted_dir: Path | None = None,
    seed: int = 42,
    sample_n: int = 10,
) -> dict[str, Any]:
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    word_counts = sorted(c["word_count"] for c in chunks)
    char_counts = sorted(c["char_count"] for c in chunks)

    vocab_all: collections.Counter[str] = collections.Counter()
    vocab_dev: collections.Counter[str] = collections.Counter()
    vocab_ascii: collections.Counter[str] = collections.Counter()

    by_source: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"docs": set(), "chunks": 0, "words": 0}
    )
    by_lang: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"docs": set(), "chunks": 0, "words": 0}
    )

    # Exhaustive anomaly tracking across ALL chunks
    anomalies: dict[str, list[dict[str, Any]]] = {
        "cmap_corrupted": [],
        "header_footer_leak": [],
        "dot_leader_leak": [],
        "toc_like_chunk": [],
        "duplicate_text": [],
        "non_nfc_unicode": [],
        "narrow_nbsp_leak": [],
        "space_before_matra": [],
        "standalone_preeti_dash": [],
        "bad_section_title": [],
        "tiny_under_40w": [],
        "oversized_over_380w": [],
    }
    seen_hashes: dict[str, str] = {}

    for c in chunks:
        cid = c["chunk_id"]
        txt = c["text"]
        src = c["source"]
        lang = c["language"]
        wc = c["word_count"]

        by_source[src]["docs"].add(c["doc_id"])
        by_source[src]["chunks"] += 1
        by_source[src]["words"] += wc

        by_lang[lang]["docs"].add(c["doc_id"])
        by_lang[lang]["chunks"] += 1
        by_lang[lang]["words"] += wc

        for tok in TOKEN_RE.findall(txt):
            vocab_all[tok] += 1
            if "\u0900" <= tok[0] <= "\u097f":
                vocab_dev[tok] += 1
            else:
                vocab_ascii[tok.lower()] += 1

        # Anomaly checks
        cmap = analyze_text_cmap(txt)
        if cmap.is_cmap_corrupted or cmap.replacement_char_count > 0 or cmap.pua_char_count > 0:
            anomalies["cmap_corrupted"].append(
                {"chunk_id": cid, "err_per_1k": cmap.structural_error_per_1k, "pua": cmap.pua_char_count}
            )

        if HEADER_FOOTER_LEAK_RE.search(txt):
            anomalies["header_footer_leak"].append(
                {"chunk_id": cid, "page": c["page"], "snippet": txt[:120]}
            )

        if DOT_LEADER_LEAK_RE.search(txt):
            anomalies["dot_leader_leak"].append({"chunk_id": cid, "page": c["page"]})

        non_empty_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if len(non_empty_lines) >= 6:
            toc_like = sum(1 for ln in non_empty_lines if TOC_LINE_RE.match(ln) and len(ln) < 90)
            tbl_like = sum(1 for ln in non_empty_lines if TABLE_LIST_LINE_RE.match(ln) and len(ln) < 100)
            if toc_like / len(non_empty_lines) >= 0.70 or tbl_like >= 8:
                anomalies["toc_like_chunk"].append(
                    {"chunk_id": cid, "page": c["page"], "ratio": round(toc_like / len(non_empty_lines), 2), "snippet": txt[:120]}
                )

        h = hashlib.sha256(re.sub(r"\s+", " ", txt).strip().encode("utf-8")).hexdigest()
        if h in seen_hashes:
            anomalies["duplicate_text"].append({"chunk_id": cid, "duplicate_of": seen_hashes[h]})
        else:
            seen_hashes[h] = cid

        if unicodedata.normalize("NFC", txt) != txt:
            anomalies["non_nfc_unicode"].append({"chunk_id": cid})

        if "\u202f" in txt:
            anomalies["narrow_nbsp_leak"].append({"chunk_id": cid, "count": txt.count("\u202f")})

        m_sbm = SPACE_BEFORE_MATRA_RE.search(txt)
        if m_sbm:
            anomalies["space_before_matra"].append(
                {"chunk_id": cid, "page": c["page"], "match": m_sbm.group(0)}
            )

        if STANDALONE_PREETI_DASH_RE.search(txt):
            anomalies["standalone_preeti_dash"].append(
                {"chunk_id": cid, "page": c["page"], "count": len(STANDALONE_PREETI_DASH_RE.findall(txt))}
            )

        if BAD_SECTION_RE.search(c["section"]):
            anomalies["bad_section_title"].append({"chunk_id": cid, "section": c["section"]})

        if wc < 40:
            anomalies["tiny_under_40w"].append(
                {"chunk_id": cid, "page": c["page"], "words": wc, "section": c["section"], "snippet": txt[:100]}
            )
        if wc > 380:
            anomalies["oversized_over_380w"].append(
                {"chunk_id": cid, "page": c["page"], "words": wc, "language": lang}
            )

    # Stratified reproducible random sample (at least 2 from each source + 1 English)
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for grp_filter in (
        lambda c: c["source"] == "NRB" and c["language"] == "ne",
        lambda c: c["source"] == "NRB" and c["language"] == "en",
        lambda c: c["source"] == "SEBON",
        lambda c: c["source"] == "NEPSE",
    ):
        pool = [c for c in chunks if grp_filter(c) and c["chunk_id"] not in used_ids]
        k = min(2, len(pool))
        for pick in rng.sample(pool, k):
            sampled.append(pick)
            used_ids.add(pick["chunk_id"])
    remaining_pool = [c for c in chunks if c["chunk_id"] not in used_ids]
    if len(sampled) < sample_n and remaining_pool:
        sampled.extend(rng.sample(remaining_pool, min(sample_n - len(sampled), len(remaining_pool))))

    # Page coverage audit against extracted JSONLs (catches accidental page drops)
    page_coverage: dict[str, Any] = {}
    if extracted_dir and extracted_dir.exists():
        by_doc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for c in chunks:
            by_doc[c["doc_id"]].append(c)
        total_ext_pages = 0
        total_covered_pages = 0
        uncovered_by_doc: dict[str, list[int]] = {}
        for ext_path in sorted(extracted_dir.glob("*.jsonl")):
            doc_id = ext_path.stem
            pages = [
                json.loads(ln)
                for ln in ext_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            total_ext_pages += len(pages)
            covered: set[int] = set()
            for c in by_doc[doc_id]:
                for p in range(c["page"], c["page_end"] + 1):
                    covered.add(p)
            missing = [int(p["page"]) for p in pages if int(p["page"]) not in covered]
            total_covered_pages += len(pages) - len(missing)
            if missing:
                uncovered_by_doc[doc_id] = missing
        page_coverage = {
            "total_extracted_pages": total_ext_pages,
            "covered_pages": total_covered_pages,
            "omitted_pages": total_ext_pages - total_covered_pages,
            "omitted_by_doc": uncovered_by_doc,
        }

    report = {
        "corpus_summary": {
            "total_docs": len({c["doc_id"] for c in chunks}),
            "total_chunks": len(chunks),
            "total_words": sum(word_counts),
            "total_chars": sum(char_counts),
            "unique_sections": len({(c["doc_id"], c["section"]) for c in chunks}),
            "word_count_dist": {
                "min": word_counts[0],
                "p5": percentile(word_counts, 0.05),
                "p10": percentile(word_counts, 0.10),
                "p25": percentile(word_counts, 0.25),
                "median": int(statistics.median(word_counts)),
                "mean": round(statistics.mean(word_counts), 1),
                "p75": percentile(word_counts, 0.75),
                "p90": percentile(word_counts, 0.90),
                "p95": percentile(word_counts, 0.95),
                "max": word_counts[-1],
            },
            "char_count_dist": {
                "min": char_counts[0],
                "median": int(statistics.median(char_counts)),
                "p90": percentile(char_counts, 0.90),
                "max": char_counts[-1],
            },
            "vocabulary": {
                "total_tokens": sum(vocab_all.values()),
                "unique_types_all": len(vocab_all),
                "unique_types_devanagari": len(vocab_dev),
                "unique_types_ascii": len(vocab_ascii),
                "top_15_devanagari_terms": vocab_dev.most_common(15),
                "top_15_ascii_terms": vocab_ascii.most_common(15),
            },
            "by_source": {
                k: {"docs": len(v["docs"]), "chunks": v["chunks"], "words": v["words"]}
                for k, v in sorted(by_source.items())
            },
            "by_language": {
                k: {"docs": len(v["docs"]), "chunks": v["chunks"], "words": v["words"]}
                for k, v in sorted(by_lang.items())
            },
        },
        "page_coverage": page_coverage,
        "anomaly_counts": {k: len(v) for k, v in anomalies.items()},
        "anomalies": anomalies,
        "sampled_chunks": [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "language": c["language"],
                "page": c["page"],
                "page_end": c["page_end"],
                "word_count": c["word_count"],
                "section": c["section"],
                "preview": c["text"][:280],
            }
            for c in sampled
        ],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Corpus Statistical Inspector & Anomaly Auditor.")
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--extracted-dir", type=Path, default=Path("data/processed/extracted"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/corpus_inspection_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    report = inspect_corpus(
        args.chunks,
        extracted_dir=args.extracted_dir,
        seed=args.seed,
        sample_n=args.samples,
    )
    s = report["corpus_summary"]
    wd = s["word_count_dist"]
    v = s["vocabulary"]

    print("=" * 90)
    print("CORPUS INSPECTION SUMMARY")
    print("=" * 90)
    print(f"Documents      : {s['total_docs']}")
    print(f"Total Chunks   : {s['total_chunks']:,} ({s['unique_sections']} unique doc-sections)")
    print(f"Total Words    : {s['total_words']:,} | Total Chars: {s['total_chars']:,}")
    print(
        f"Word Dist      : min={wd['min']}, p10={wd['p10']}, p25={wd['p25']}, "
        f"median={wd['median']}, mean={wd['mean']}, p90={wd['p90']}, max={wd['max']}"
    )
    print(
        f"Vocabulary     : {v['unique_types_all']:,} unique types "
        f"(Devanagari={v['unique_types_devanagari']:,}, ASCII={v['unique_types_ascii']:,})"
    )
    print(f"By Source      : {s['by_source']}")
    print(f"By Language    : {s['by_language']}")
    if report.get("page_coverage"):
        pc = report["page_coverage"]
        print(
            f"Page Coverage  : {pc['covered_pages']}/{pc['total_extracted_pages']} pages covered "
            f"({pc['omitted_pages']} omitted: blank/cover/TOC)"
        )

    print("\n" + "=" * 90)
    print("EXHAUSTIVE ANOMALY SCAN (ALL CHUNKS)")
    print("=" * 90)
    for k, cnt in report["anomaly_counts"].items():
        flag = "OK" if cnt == 0 else "CHECK"
        print(f"  [{flag:<5}] {k:<24}: {cnt}")
        if cnt > 0:
            for item in report["anomalies"][k][:5]:
                print(f"          -> {item}")

    print("\n" + "=" * 90)
    print(f"{len(report['sampled_chunks'])} STRATIFIED RANDOM CHUNKS (seed={args.seed})")
    print("=" * 90)
    for idx, sc in enumerate(report["sampled_chunks"], start=1):
        print(
            f"\n[{idx:02d}] {sc['chunk_id']} | {sc['source']}/{sc['language']} | "
            f"p.{sc['page']}-{sc['page_end']} | {sc['word_count']}w"
        )
        print(f"     SECTION: {sc['section']}")
        print(f"     TEXT   : {sc['preview'].replace(chr(10), ' // ')}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full inspection report to: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
