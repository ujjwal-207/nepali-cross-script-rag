"""Pre-triage quality auditor and priority queue builder for human evaluation review.

Inspects candidate drafts in ``data/eval/draft_qa.jsonl``, flags common LLM
drafting issues (missing regulation context, awkward/typo Romanized Nepali,
yes/no phrasing, short quotes), and produces a balanced, priority-ordered queue
across NRB, SEBON, and NEPSE so the human reviewer sees the strongest candidates
first.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CONTEXT_KEYWORDS_EN = (
    "nrb",
    "rastra bank",
    "sebon",
    "nepse",
    "cds",
    "monetary policy",
    "unified directive",
    "securities act",
    "bylaw",
    "regulation",
    "directive",
    "2063",
    "2064",
    "2067",
    "2068",
    "2069",
    "2073",
    "2074",
    "2075",
    "2082",
    "2083",
    "margin",
    "broker",
    "merchant banker",
    "mutual fund",
    "credit rating",
    "clearing",
    "settlement",
    "listing",
    "ipo",
    "corporate governance",
    "stock exchange",
    "commercial bank",
    "development bank",
    "finance company",
    "payment system",
    "bfi",
)

NEPALI_FUNCTION_WORDS = frozenset(
    {
        "ko",
        "ma",
        "le",
        "ra",
        "wa",
        "kati",
        "ke",
        "kun",
        "kasari",
        "kasle",
        "kahile",
        "kina",
        "hunchha",
        "huncha",
        "parcha",
        "parchha",
        "cha",
        "chha",
        "garna",
        "sakincha",
        "sakinchha",
        "anusar",
        "bhitra",
        "samma",
        "lagi",
        "bata",
        "garincha",
        "garinchha",
    }
)

AWKWARD_ROMANIZED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("typo_parchdain", re.compile(r"\bparchdain\b", re.IGNORECASE)),
    ("english_world_prefix", re.compile(r"\bworld\s+(?:arthatantra|mudrasphiti)\b", re.IGNORECASE)),
    ("hyphenated_dhitopatra", re.compile(r"\bdhito-patra\b", re.IGNORECASE)),
    ("stiff_ba_conjunction", re.compile(r"\bba\s+(?:ain|anyai|niyam)\b", re.IGNORECASE)),
    ("double_aa_spelling", re.compile(r"\baavashyak\b", re.IGNORECASE)),
)

YES_NO_EN_RE = re.compile(r"^(?:is|are|does|do|can|must|should|will|has|have)\b", re.IGNORECASE)
YES_NO_ROM_RE = re.compile(r"\bki\s+(?:haina|parchdain|pardaina|nai)\b", re.IGNORECASE)


def audit_draft_item(item: dict[str, Any]) -> dict[str, Any]:
    """Compute advisory quality flags and a 0-100 triage priority score for one draft."""
    flags: list[str] = []
    score = 100

    q_eng = str(item.get("query_english", "")).strip()
    q_rom = str(item.get("query_romanized", "")).strip()
    q_eng_lower = q_eng.lower()
    q_rom_lower = q_rom.lower()

    # 1. Missing explicit document/domain context
    if not any(kw in q_eng_lower for kw in CONTEXT_KEYWORDS_EN):
        flags.append("missing_doc_context")
        score -= 22

    # 2. Short or vague queries
    if len(q_eng) < 45 or len(q_rom) < 35:
        flags.append("short_query")
        score -= 15

    # 3. Awkward LLM Romanized Nepali phrasing or missing Nepali function words
    rom_tokens = set(re.findall(r"[a-z]+", q_rom_lower))
    awkward_hit = False
    for _label, pat in AWKWARD_ROMANIZED_PATTERNS:
        if pat.search(q_rom):
            awkward_hit = True
            break
    if len(rom_tokens & NEPALI_FUNCTION_WORDS) < 2:
        awkward_hit = True
    if awkward_hit:
        flags.append("awkward_romanized")
        score -= 18

    # 4. Yes/No style question (often less informative than factual/numerical/rule)
    if YES_NO_EN_RE.search(q_eng) or YES_NO_ROM_RE.search(q_rom):
        flags.append("yes_no_question")
        score -= 12

    # 5. Short evidence quote
    quotes = item.get("gold_evidence_quotes") or []
    quote_len = len(str(quotes[0].get("quote", "")).strip()) if quotes else 0
    if quote_len < 35:
        flags.append("short_quote")
        score -= 10

    # Small priority bonuses for high-value benchmark diversity
    if item.get("question_type") == "numerical":
        score += 4
    elif item.get("question_type") == "policy_rule":
        score += 2
    if item.get("difficulty") in ("medium", "hard"):
        score += 3

    score = max(0, min(100, score))

    if score >= 85 and not flags:
        tier = "high"
    elif score >= 65:
        tier = "medium"
    else:
        tier = "low"

    return {
        "qid": item["qid"],
        "source_authority": item.get("source_authority", ""),
        "target_doc_id": (item.get("target_doc_ids") or [""])[0],
        "gold_chunk_id": (item.get("gold_chunk_ids") or [""])[0],
        "question_type": item.get("question_type", ""),
        "score": score,
        "tier": tier,
        "flags": flags,
    }


def build_triage_queue(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit all drafts and return a balanced, priority-ordered review queue."""
    audited = [audit_draft_item(it) for it in items]
    by_qid = {a["qid"]: a for a in audited}

    # Group by authority, sort each group by (tier/score desc, 1st item per chunk before 2nd)
    seen_chunks: set[str] = set()
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # First pass: sort globally by score desc, qid asc so first pick per chunk is the best one
    for rec in sorted(audited, key=lambda r: (-r["score"], r["qid"])):
        is_second_from_chunk = rec["gold_chunk_id"] in seen_chunks
        seen_chunks.add(rec["gold_chunk_id"])
        rec_copy = dict(rec)
        rec_copy["second_from_same_chunk"] = is_second_from_chunk
        # Slightly deprioritize 2nd question from same chunk so reviewer gets max chunk diversity first
        rec_copy["sort_key"] = (
            1 if is_second_from_chunk else 0,
            -rec["score"],
            rec["qid"],
        )
        by_source[rec["source_authority"]].append(rec_copy)

    for src in by_source:
        by_source[src].sort(key=lambda r: r["sort_key"])

    # Round-robin interleave across NRB, SEBON, NEPSE (weighted 2:2:1 to mirror corpus)
    pattern = ("NRB", "SEBON", "NRB", "SEBON", "NEPSE")
    indices = {src: 0 for src in ("NRB", "SEBON", "NEPSE")}
    ordered_qids: list[str] = []

    while len(ordered_qids) < len(audited):
        progressed = False
        for src in pattern:
            bucket = by_source.get(src, [])
            idx = indices.get(src, 0)
            if idx < len(bucket):
                ordered_qids.append(bucket[idx]["qid"])
                indices[src] = idx + 1
                progressed = True
        if not progressed:
            # Flush any remaining authorities
            for src, bucket in sorted(by_source.items()):
                idx = indices.get(src, 0)
                while idx < len(bucket):
                    ordered_qids.append(bucket[idx]["qid"])
                    idx += 1
                indices[src] = idx
            break

    tier_counts = Counter(r["tier"] for r in audited)
    flag_counts = Counter(f for r in audited for f in r["flags"])

    return {
        "total_drafts": len(audited),
        "by_tier": dict(sorted(tier_counts.items())),
        "by_flag": dict(sorted(flag_counts.items())),
        "ordered_qids": ordered_qids,
        "items": {
            qid: {k: v for k, v in by_qid[qid].items() if k != "sort_key"}
            for qid in ordered_qids
        },
    }


def run_triage(
    draft_path: Path = Path("data/eval/draft_qa.jsonl"),
    report_path: Path = Path("data/eval/draft_triage_report.json"),
) -> dict[str, Any]:
    """Load draft_qa.jsonl, run pre-triage, and write draft_triage_report.json."""
    items = [
        json.loads(line)
        for line in draft_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    triage = build_triage_queue(items)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(triage, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return triage
