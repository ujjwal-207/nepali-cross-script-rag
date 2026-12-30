"""Schema definitions and corpus-grounded validator for the NEPSE Cross-Script RAG eval set.

Validates:
  1. Strict JSON schema structure, required fields, types, and cross-field invariants
     (including draft_model provenance to prevent LLM-as-a-judge circularity).
  2. Cross-script linguistic hygiene (NFC Devanagari, casual ASCII Romanized Nepali without
     IAST diacritics or Devanagari chars, orthographic query_romanized_variants, distinct English query).
  3. Inter-Annotator Agreement (IAA) peer verification records (peer_verifications) for
     computing Cohen's kappa / Fleiss' kappa.
  4. Live corpus grounding against data/processed/chunks.jsonl:
     - Every gold_chunk_id & acceptable_chunk_id exists in chunks.jsonl.
     - Enforces Nepali-only (language='ne') chunks by default to prevent English document
       leakage (nrb_mp_2082_83_en) in the primary cross-script benchmark.
     - Every gold_chunk_id has >= 1 verbatim gold_evidence_quote present in that chunk's text.
     - target_doc_ids and source_authority exactly match corpus metadata.
  5. Advisory IR-hygiene warnings:
     - Overlap-neighbor leak detection (checks if a gold quote also appears verbatim in c_{i-1}/c_{i+1}).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QID_RE = re.compile(r"^q_[0-9]{4}$")
CHUNK_ID_RE = re.compile(r"^([a-z0-9_]+)_c([0-9]{3,})$")
DOC_ID_RE = re.compile(r"^[a-z0-9_]+$")
ANNOTATOR_ID_RE = re.compile(r"^[a-z0-9_-]{2,32}$")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
# Academic IAST transliteration diacritics that real Nepali users do not type
IAST_DIACRITIC_RE = re.compile(r"[āīūṛṝḷṃḥṅñṭḍṇśṣĀĪŪṚṜḶṂḤṄÑṬḌṆŚṢ]")
WHITESPACE_RE = re.compile(r"\s+")

REQUIRED_FIELDS = frozenset(
    {
        "qid",
        "query_devanagari",
        "query_romanized",
        "query_romanized_variants",
        "query_english",
        "question_type",
        "evidence_mode",
        "gold_chunk_ids",
        "acceptable_chunk_ids",
        "gold_evidence_quotes",
        "gold_answer",
        "gold_answer_ne",
        "key_facts",
        "source_authority",
        "target_doc_ids",
        "difficulty",
        "unanswerable_reason",
        "code_mixed_romanized",
        "creation_method",
        "draft_model",
        "verified_by_human",
        "peer_verifications",
        "notes",
    }
)

QUESTION_TYPES = frozenset(
    {"factual", "numerical", "policy_rule", "multi_clause", "unanswerable"}
)
EVIDENCE_MODES = frozenset({"single", "multi_clause", "none"})
SOURCE_AUTHORITIES = frozenset({"NRB", "SEBON", "NEPSE", "MULTI", "OUT_OF_SCOPE"})
DIFFICULTIES = frozenset({"easy", "medium", "hard"})
UNANSWERABLE_REASONS = frozenset(
    {
        "live_market_data",
        "out_of_corpus_regulation",
        "false_premise",
        "entity_specific_disclosure",
    }
)
CREATION_METHODS = frozenset({"human_authored", "llm_draft_human_verified"})
PEER_VERDICTS = frozenset({"valid", "needs_revision", "invalid"})
PEER_VERIFICATION_KEYS = frozenset({"annotator_id", "verdict", "is_answerable", "notes"})


def normalize_ws(text: str) -> str:
    """Collapse consecutive whitespace to a single space for line-wrap-safe quote matching."""
    return WHITESPACE_RE.sub(" ", text).strip()


def load_chunks_index(chunks_path: Path) -> dict[str, dict[str, Any]]:
    """Load data/processed/chunks.jsonl into a chunk_id -> chunk dict."""
    index: dict[str, dict[str, Any]] = {}
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            cid = chunk["chunk_id"]
            if cid in index:
                raise ValueError(f"Duplicate chunk_id {cid!r} in {chunks_path} at line {line_no}")
            index[cid] = chunk
    return index


def _adjacent_chunk_ids(chunk_id: str) -> list[str]:
    """Return previous and next chunk_id strings within the same document."""
    m = CHUNK_ID_RE.match(chunk_id)
    if not m:
        return []
    doc_id, num_str = m.group(1), m.group(2)
    width = len(num_str)
    idx = int(num_str)
    neighbors: list[str] = []
    if idx > 1:
        neighbors.append(f"{doc_id}_c{idx - 1:0{width}d}")
    neighbors.append(f"{doc_id}_c{idx + 1:0{width}d}")
    return neighbors


@dataclass
class ValidationReport:
    """Structured output of validating an eval dataset or single item."""

    total_items: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def validate_item(
    item: Any,
    chunks_index: dict[str, dict[str, Any]] | None = None,
    *,
    require_verified: bool = False,
    allow_english_chunks: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate a single evaluation item. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(item, dict):
        return ["Item must be a JSON object"], warnings

    qid = item.get("qid", "<missing_qid>")
    prefix = f"[{qid}]"

    # 1. Exact key set check
    keys = set(item.keys())
    missing = sorted(REQUIRED_FIELDS - keys)
    extra = sorted(keys - REQUIRED_FIELDS)
    if missing:
        errors.append(f"{prefix} Missing required fields: {missing}")
    if extra:
        errors.append(f"{prefix} Unexpected extra fields: {extra}")
    if missing:
        return errors, warnings

    # 2. qid format
    if not isinstance(item["qid"], str) or not QID_RE.match(item["qid"]):
        errors.append(f"{prefix} qid must match ^q_[0-9]{{4}}$")

    # 3. String field checks & script hygiene
    for field_name, min_len, max_len in [
        ("query_devanagari", 5, 400),
        ("query_romanized", 5, 400),
        ("query_english", 5, 400),
        ("gold_answer", 10, 1200),
        ("gold_answer_ne", 10, 1200),
        ("notes", 0, 500),
    ]:
        val = item[field_name]
        if not isinstance(val, str):
            errors.append(f"{prefix} {field_name} must be a string")
            continue
        stripped = val.strip()
        if len(stripped) < min_len or len(stripped) > max_len:
            errors.append(
                f"{prefix} {field_name} length {len(stripped)} outside [{min_len}, {max_len}]"
            )

    q_dev = item["query_devanagari"]
    q_rom = item["query_romanized"]
    q_eng = item["query_english"]
    ans_en = item["gold_answer"]
    ans_ne = item["gold_answer_ne"]

    if isinstance(q_dev, str):
        if unicodedata.normalize("NFC", q_dev) != q_dev:
            errors.append(f"{prefix} query_devanagari is not NFC-normalized")
        if len(DEVANAGARI_RE.findall(q_dev)) < 2:
            errors.append(f"{prefix} query_devanagari must contain Devanagari text")

    if isinstance(q_rom, str):
        if DEVANAGARI_RE.search(q_rom):
            errors.append(f"{prefix} query_romanized must not contain Devanagari characters")
        if IAST_DIACRITIC_RE.search(q_rom):
            errors.append(
                f"{prefix} query_romanized contains IAST diacritics; use natural casual ASCII Romanized Nepali"
            )
        if len(ASCII_LETTER_RE.findall(q_rom)) < 2:
            errors.append(f"{prefix} query_romanized must contain ASCII text")

    if isinstance(q_eng, str):
        if DEVANAGARI_RE.search(q_eng):
            errors.append(f"{prefix} query_english must not contain Devanagari characters")
        if len(ASCII_LETTER_RE.findall(q_eng)) < 2:
            errors.append(f"{prefix} query_english must contain English text")

    if isinstance(q_rom, str) and isinstance(q_eng, str):
        if normalize_ws(q_rom).lower() == normalize_ws(q_eng).lower():
            errors.append(f"{prefix} query_romanized cannot be identical to query_english")

    if isinstance(ans_ne, str):
        if unicodedata.normalize("NFC", ans_ne) != ans_ne:
            errors.append(f"{prefix} gold_answer_ne is not NFC-normalized")
        if len(DEVANAGARI_RE.findall(ans_ne)) < 2:
            errors.append(f"{prefix} gold_answer_ne must contain Devanagari text")

    if isinstance(ans_en, str) and len(ASCII_LETTER_RE.findall(ans_en)) < 2:
        errors.append(f"{prefix} gold_answer must contain English text")

    # 4. Enum & boolean checks
    q_type = item["question_type"]
    ev_mode = item["evidence_mode"]
    auth = item["source_authority"]
    diff = item["difficulty"]
    unans_reason = item["unanswerable_reason"]
    creation = item["creation_method"]

    if q_type not in QUESTION_TYPES:
        errors.append(f"{prefix} Invalid question_type: {q_type!r}")
    if ev_mode not in EVIDENCE_MODES:
        errors.append(f"{prefix} Invalid evidence_mode: {ev_mode!r}")
    if auth not in SOURCE_AUTHORITIES:
        errors.append(f"{prefix} Invalid source_authority: {auth!r}")
    if diff not in DIFFICULTIES:
        errors.append(f"{prefix} Invalid difficulty: {diff!r}")
    if unans_reason is not None and unans_reason not in UNANSWERABLE_REASONS:
        errors.append(f"{prefix} Invalid unanswerable_reason: {unans_reason!r}")
    if creation not in CREATION_METHODS:
        errors.append(f"{prefix} Invalid creation_method: {creation!r}")
    draft_model = item["draft_model"]
    if creation == "human_authored":
        if draft_model is not None:
            errors.append(
                f"{prefix} draft_model must be null when creation_method='human_authored'"
            )
    elif creation == "llm_draft_human_verified":
        if not isinstance(draft_model, str) or not (2 <= len(draft_model.strip()) <= 80):
            errors.append(
                f"{prefix} draft_model must be a non-empty string (2-80 chars) when "
                f"creation_method='llm_draft_human_verified'"
            )
    if not isinstance(item["code_mixed_romanized"], bool):
        errors.append(f"{prefix} code_mixed_romanized must be a boolean")
    if not isinstance(item["verified_by_human"], bool):
        errors.append(f"{prefix} verified_by_human must be a boolean")
    elif require_verified and not item["verified_by_human"]:
        errors.append(f"{prefix} verified_by_human must be true for frozen/verified splits")

    # Romanized orthographic variants (spelling variance robustness)
    rom_variants = item["query_romanized_variants"]
    if not isinstance(rom_variants, list):
        errors.append(f"{prefix} query_romanized_variants must be a list")
    else:
        if len(rom_variants) > 5:
            errors.append(
                f"{prefix} query_romanized_variants has {len(rom_variants)} items (max 5)"
            )
        seen_rom_norms: set[str] = set()
        if isinstance(q_rom, str):
            seen_rom_norms.add(normalize_ws(q_rom).lower())
        eng_norm = normalize_ws(q_eng).lower() if isinstance(q_eng, str) else ""
        for idx, var in enumerate(rom_variants):
            if not isinstance(var, str):
                errors.append(f"{prefix} query_romanized_variants[{idx}] must be a string")
                continue
            stripped_var = var.strip()
            if not (5 <= len(stripped_var) <= 400):
                errors.append(
                    f"{prefix} query_romanized_variants[{idx}] length {len(stripped_var)} outside [5, 400]"
                )
            if DEVANAGARI_RE.search(var):
                errors.append(
                    f"{prefix} query_romanized_variants[{idx}] must not contain Devanagari characters"
                )
            if IAST_DIACRITIC_RE.search(var):
                errors.append(
                    f"{prefix} query_romanized_variants[{idx}] contains IAST diacritics; "
                    f"use natural casual ASCII Romanized Nepali"
                )
            if len(ASCII_LETTER_RE.findall(var)) < 2:
                errors.append(
                    f"{prefix} query_romanized_variants[{idx}] must contain ASCII text"
                )
            var_norm = normalize_ws(var).lower()
            if var_norm == eng_norm and eng_norm:
                errors.append(
                    f"{prefix} query_romanized_variants[{idx}] cannot be identical to query_english"
                )
            if var_norm in seen_rom_norms:
                errors.append(
                    f"{prefix} query_romanized_variants[{idx}] duplicates query_romanized or another variant"
                )
            else:
                seen_rom_norms.add(var_norm)

    # Peer verifications (Inter-Annotator Agreement / Cohen's & Fleiss' kappa)
    peer_vers = item["peer_verifications"]
    if not isinstance(peer_vers, list):
        errors.append(f"{prefix} peer_verifications must be a list")
    else:
        if len(peer_vers) > 5:
            errors.append(
                f"{prefix} peer_verifications has {len(peer_vers)} items (max 5)"
            )
        seen_annotators: set[str] = set()
        for idx, pv in enumerate(peer_vers):
            if not isinstance(pv, dict) or set(pv.keys()) != PEER_VERIFICATION_KEYS:
                errors.append(
                    f"{prefix} peer_verifications[{idx}] must have exact keys "
                    f"{sorted(PEER_VERIFICATION_KEYS)}"
                )
                continue
            ann_id = pv["annotator_id"]
            if not isinstance(ann_id, str) or not ANNOTATOR_ID_RE.match(ann_id):
                errors.append(
                    f"{prefix} peer_verifications[{idx}].annotator_id invalid: {ann_id!r}"
                )
            elif ann_id in seen_annotators:
                errors.append(
                    f"{prefix} Duplicate annotator_id {ann_id!r} in peer_verifications"
                )
            else:
                seen_annotators.add(ann_id)
            if pv["verdict"] not in PEER_VERDICTS:
                errors.append(
                    f"{prefix} peer_verifications[{idx}].verdict invalid: {pv['verdict']!r}"
                )
            if not isinstance(pv["is_answerable"], bool):
                errors.append(
                    f"{prefix} peer_verifications[{idx}].is_answerable must be a boolean"
                )
            if not isinstance(pv["notes"], str) or len(pv["notes"].strip()) > 300:
                errors.append(
                    f"{prefix} peer_verifications[{idx}].notes must be a string <= 300 chars"
                )

    # 5. Array checks
    gold_ids = item["gold_chunk_ids"]
    acc_ids = item["acceptable_chunk_ids"]
    quotes = item["gold_evidence_quotes"]
    key_facts = item["key_facts"]
    target_docs = item["target_doc_ids"]

    for arr_name, arr_val in [
        ("gold_chunk_ids", gold_ids),
        ("acceptable_chunk_ids", acc_ids),
        ("gold_evidence_quotes", quotes),
        ("key_facts", key_facts),
        ("target_doc_ids", target_docs),
    ]:
        if not isinstance(arr_val, list):
            errors.append(f"{prefix} {arr_name} must be a list")

    if not all(isinstance(x, list) for x in [gold_ids, acc_ids, quotes, key_facts, target_docs]):
        return errors, warnings

    for cid in gold_ids:
        if not isinstance(cid, str) or not CHUNK_ID_RE.match(cid):
            errors.append(f"{prefix} Invalid gold_chunk_id format: {cid!r}")
    for cid in acc_ids:
        if not isinstance(cid, str) or not CHUNK_ID_RE.match(cid):
            errors.append(f"{prefix} Invalid acceptable_chunk_id format: {cid!r}")

    if len(set(gold_ids)) != len(gold_ids):
        errors.append(f"{prefix} Duplicate entries in gold_chunk_ids")
    if len(set(acc_ids)) != len(acc_ids):
        errors.append(f"{prefix} Duplicate entries in acceptable_chunk_ids")
    overlap_ids = set(gold_ids) & set(acc_ids)
    if overlap_ids:
        errors.append(
            f"{prefix} acceptable_chunk_ids must be disjoint from gold_chunk_ids: {sorted(overlap_ids)}"
        )

    for doc_id in target_docs:
        if not isinstance(doc_id, str) or not DOC_ID_RE.match(doc_id):
            errors.append(f"{prefix} Invalid target_doc_id format: {doc_id!r}")
    if len(set(target_docs)) != len(target_docs):
        errors.append(f"{prefix} Duplicate entries in target_doc_ids")

    if len(key_facts) > 6:
        errors.append(f"{prefix} key_facts has {len(key_facts)} items (max 6)")
    for kf in key_facts:
        if not isinstance(kf, str) or not (1 <= len(kf.strip()) <= 160):
            errors.append(f"{prefix} Invalid key_fact: {kf!r}")

    # 6. Cross-field invariants for unanswerable vs answerable vs multi_clause
    if q_type == "unanswerable":
        if ev_mode != "none":
            errors.append(f"{prefix} unanswerable item must have evidence_mode='none'")
        if gold_ids:
            errors.append(f"{prefix} unanswerable item must have empty gold_chunk_ids")
        if acc_ids:
            errors.append(f"{prefix} unanswerable item must have empty acceptable_chunk_ids")
        if quotes:
            errors.append(f"{prefix} unanswerable item must have empty gold_evidence_quotes")
        if key_facts:
            errors.append(f"{prefix} unanswerable item must have empty key_facts")
        if auth != "OUT_OF_SCOPE":
            errors.append(f"{prefix} unanswerable item must have source_authority='OUT_OF_SCOPE'")
        if target_docs:
            errors.append(f"{prefix} unanswerable item must have empty target_doc_ids")
        if unans_reason is None:
            errors.append(f"{prefix} unanswerable item must set unanswerable_reason")
    else:
        if ev_mode == "none":
            errors.append(f"{prefix} answerable item cannot have evidence_mode='none'")
        if not gold_ids:
            errors.append(f"{prefix} answerable item must have >= 1 gold_chunk_ids")
        if not quotes:
            errors.append(f"{prefix} answerable item must have >= 1 gold_evidence_quotes")
        if not key_facts:
            errors.append(f"{prefix} answerable item must have >= 1 key_facts")
        if auth == "OUT_OF_SCOPE":
            errors.append(f"{prefix} answerable item cannot have source_authority='OUT_OF_SCOPE'")
        if not target_docs:
            errors.append(f"{prefix} answerable item must have >= 1 target_doc_ids")
        if unans_reason is not None:
            errors.append(f"{prefix} answerable item must have unanswerable_reason=null")

    if q_type == "multi_clause":
        if ev_mode != "multi_clause":
            errors.append(f"{prefix} multi_clause item must have evidence_mode='multi_clause'")
        if len(gold_ids) < 2:
            errors.append(f"{prefix} multi_clause item must have >= 2 gold_chunk_ids")

    # 7. Evidence quote structure & coverage
    quoted_cids: set[str] = set()
    for idx, qobj in enumerate(quotes):
        if not isinstance(qobj, dict) or set(qobj.keys()) != {"chunk_id", "quote"}:
            errors.append(
                f"{prefix} gold_evidence_quotes[{idx}] must have exact keys {{'chunk_id', 'quote'}}"
            )
            continue
        q_cid = qobj["chunk_id"]
        q_txt = qobj["quote"]
        if not isinstance(q_cid, str) or q_cid not in gold_ids:
            errors.append(
                f"{prefix} gold_evidence_quotes[{idx}].chunk_id {q_cid!r} not in gold_chunk_ids"
            )
        else:
            quoted_cids.add(q_cid)
        if not isinstance(q_txt, str) or not (10 <= len(q_txt.strip()) <= 1000):
            errors.append(
                f"{prefix} gold_evidence_quotes[{idx}].quote length must be in [10, 1000]"
            )

    missing_quotes = [cid for cid in gold_ids if cid not in quoted_cids]
    if missing_quotes:
        errors.append(f"{prefix} Missing gold_evidence_quotes for gold_chunk_ids: {missing_quotes}")

    # 8. Live corpus grounding checks (if chunks_index provided)
    if chunks_index is not None and q_type != "unanswerable":
        all_ref_cids = list(gold_ids) + list(acc_ids)
        missing_from_corpus = [cid for cid in all_ref_cids if cid not in chunks_index]
        if missing_from_corpus:
            errors.append(f"{prefix} chunk_id(s) not found in corpus: {missing_from_corpus}")
        else:
            # Prevent parallel English document leakage in primary cross-script benchmark
            if not allow_english_chunks:
                for cid in all_ref_cids:
                    lang = chunks_index[cid].get("language")
                    if lang != "ne":
                        errors.append(
                            f"{prefix} Non-Nepali chunk {cid!r} (language={lang!r}) is disallowed "
                            f"in primary cross-script eval to prevent English document leakage "
                            f"(use allow_english_chunks=True only for parallel-corpus ablations)"
                        )

            # Verify target_doc_ids & source_authority against corpus metadata
            derived_docs = sorted({chunks_index[cid]["doc_id"] for cid in gold_ids})
            if sorted(target_docs) != derived_docs:
                errors.append(
                    f"{prefix} target_doc_ids {sorted(target_docs)} != corpus doc_ids {derived_docs}"
                )

            derived_sources = {chunks_index[cid]["source"] for cid in gold_ids}
            expected_auth = (
                next(iter(derived_sources)) if len(derived_sources) == 1 else "MULTI"
            )
            if auth != expected_auth:
                errors.append(
                    f"{prefix} source_authority {auth!r} != corpus-derived {expected_auth!r}"
                )

            # Verify every evidence quote appears verbatim in its chunk (whitespace-normalized)
            for idx, qobj in enumerate(quotes):
                if not isinstance(qobj, dict):
                    continue
                q_cid = qobj.get("chunk_id")
                q_txt = qobj.get("quote")
                if not isinstance(q_cid, str) or not isinstance(q_txt, str):
                    continue
                if q_cid not in chunks_index:
                    continue
                norm_quote = normalize_ws(q_txt)
                norm_chunk = normalize_ws(chunks_index[q_cid]["text"])
                if norm_quote not in norm_chunk:
                    errors.append(
                        f"{prefix} gold_evidence_quotes[{idx}] not found verbatim in {q_cid}"
                    )
                else:
                    # Advisory overlap-neighbor check
                    known_set = set(gold_ids) | set(acc_ids)
                    for nb_cid in _adjacent_chunk_ids(q_cid):
                        if nb_cid in chunks_index and nb_cid not in known_set:
                            if norm_quote in normalize_ws(chunks_index[nb_cid]["text"]):
                                warnings.append(
                                    f"{prefix} Quote from {q_cid} also appears verbatim in adjacent "
                                    f"overlap chunk {nb_cid}; consider adding {nb_cid} to acceptable_chunk_ids"
                                )

    return errors, warnings


def validate_jsonl_file(
    eval_path: Path,
    chunks_path: Path | None = None,
    *,
    require_verified: bool = False,
    allow_english_chunks: bool = False,
) -> ValidationReport:
    """Validate an entire JSONL evaluation file."""
    report = ValidationReport()
    chunks_index = load_chunks_index(chunks_path) if chunks_path else None

    seen_qids: set[str] = set()
    seen_eng: dict[str, str] = {}
    seen_rom: dict[str, str] = {}
    seen_dev: dict[str, str] = {}

    by_type: Counter[str] = Counter()
    by_auth: Counter[str] = Counter()
    by_diff: Counter[str] = Counter()
    by_creation: Counter[str] = Counter()
    by_draft_model: Counter[str] = Counter()
    verified_count = 0
    code_mixed_count = 0
    with_rom_variants = 0
    with_peer_verifications = 0

    with eval_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                report.errors.append(f"Line {line_no}: Invalid JSON ({exc})")
                continue

            report.total_items += 1
            item_errors, item_warnings = validate_item(
                item,
                chunks_index,
                require_verified=require_verified,
                allow_english_chunks=allow_english_chunks,
            )
            report.errors.extend(item_errors)
            report.warnings.extend(item_warnings)

            if isinstance(item, dict):
                qid = item.get("qid", f"line_{line_no}")
                if qid in seen_qids:
                    report.errors.append(f"Line {line_no}: Duplicate qid {qid!r}")
                seen_qids.add(qid)

                for field_name, seen_map in [
                    ("query_english", seen_eng),
                    ("query_romanized", seen_rom),
                    ("query_devanagari", seen_dev),
                ]:
                    val = item.get(field_name)
                    if isinstance(val, str):
                        key = normalize_ws(val).lower()
                        if key in seen_map:
                            report.errors.append(
                                f"[{qid}] Duplicate {field_name} matches {seen_map[key]}"
                            )
                        else:
                            seen_map[key] = qid

                by_type[str(item.get("question_type"))] += 1
                by_auth[str(item.get("source_authority"))] += 1
                by_diff[str(item.get("difficulty"))] += 1
                by_creation[str(item.get("creation_method"))] += 1
                dm = item.get("draft_model")
                by_draft_model[str(dm) if dm is not None else "none"] += 1
                if item.get("verified_by_human") is True:
                    verified_count += 1
                if item.get("code_mixed_romanized") is True:
                    code_mixed_count += 1
                if isinstance(item.get("query_romanized_variants"), list) and item["query_romanized_variants"]:
                    with_rom_variants += 1
                if isinstance(item.get("peer_verifications"), list) and item["peer_verifications"]:
                    with_peer_verifications += 1

    report.stats = {
        "total_items": report.total_items,
        "verified_by_human": verified_count,
        "code_mixed_romanized": code_mixed_count,
        "items_with_romanized_variants": with_rom_variants,
        "items_with_peer_verifications": with_peer_verifications,
        "by_question_type": dict(sorted(by_type.items())),
        "by_source_authority": dict(sorted(by_auth.items())),
        "by_difficulty": dict(sorted(by_diff.items())),
        "by_creation_method": dict(sorted(by_creation.items())),
        "by_draft_model": dict(sorted(by_draft_model.items())),
    }
    return report
