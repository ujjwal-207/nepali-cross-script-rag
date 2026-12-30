"""Unit and real-corpus integration tests for evaluation schema & validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.evaluation.eval_schema import (
    REQUIRED_FIELDS,
    load_chunks_index,
    validate_item,
    validate_jsonl_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "data" / "eval" / "schema.json"
SEED_PATH = REPO_ROOT / "data" / "eval" / "seed_10.jsonl"
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"


@pytest.fixture(scope="module")
def chunks_index():
    return load_chunks_index(CHUNKS_PATH)


@pytest.fixture(scope="module")
def seed_items():
    return [json.loads(line) for line in SEED_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_schema_json_is_valid_and_complete():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(schema["required"]) == REQUIRED_FIELDS
    assert set(schema["properties"].keys()) == REQUIRED_FIELDS


def test_seed_10_passes_strict_live_corpus_validation():
    report = validate_jsonl_file(SEED_PATH, chunks_path=CHUNKS_PATH, require_verified=True)
    assert report.is_valid, f"Unexpected errors: {report.errors}"
    assert report.warnings == [], f"Unexpected warnings: {report.warnings}"
    assert report.total_items == 10
    assert report.stats["verified_by_human"] == 10
    assert set(report.stats["by_question_type"].keys()) == {
        "factual",
        "numerical",
        "policy_rule",
        "multi_clause",
        "unanswerable",
    }
    assert set(report.stats["by_source_authority"].keys()) == {
        "NRB",
        "SEBON",
        "NEPSE",
        "OUT_OF_SCOPE",
    }


def test_rejects_iast_diacritics_in_romanized(seed_items, chunks_index):
    bad = copy.deepcopy(seed_items[0])
    bad["query_romanized"] = "Śeyar dhito karjā ko sīmā kati chha?"
    errors, _ = validate_item(bad, chunks_index)
    assert any("IAST diacritics" in e for e in errors)


def test_rejects_script_contamination_and_english_copy(seed_items, chunks_index):
    bad_dev_in_rom = copy.deepcopy(seed_items[0])
    bad_dev_in_rom["query_romanized"] = "SEBON को board ma ko chha?"
    errors, _ = validate_item(bad_dev_in_rom, chunks_index)
    assert any("query_romanized must not contain Devanagari" in e for e in errors)

    bad_same = copy.deepcopy(seed_items[0])
    bad_same["query_romanized"] = bad_same["query_english"]
    errors, _ = validate_item(bad_same, chunks_index)
    assert any("cannot be identical to query_english" in e for e in errors)


def test_rejects_fabricated_quote_and_missing_chunk(seed_items, chunks_index):
    bad_quote = copy.deepcopy(seed_items[0])
    bad_quote["gold_evidence_quotes"][0]["quote"] = "यो वाक्य वास्तविक दस्तावेजमा कतै पनि छैन।"
    errors, _ = validate_item(bad_quote, chunks_index)
    assert any("not found verbatim" in e for e in errors)

    bad_cid = copy.deepcopy(seed_items[0])
    bad_cid["gold_chunk_ids"] = ["fake_doc_2099_c999"]
    bad_cid["gold_evidence_quotes"] = [
        {"chunk_id": "fake_doc_2099_c999", "quote": "Some fabricated quote text here."}
    ]
    errors, _ = validate_item(bad_cid, chunks_index)
    assert any("not found in corpus" in e for e in errors)


def test_rejects_mismatched_authority_and_doc_id(seed_items, chunks_index):
    bad = copy.deepcopy(seed_items[0])
    bad["source_authority"] = "NRB"
    bad["target_doc_ids"] = ["nrb_mp_2082_83_ne"]
    errors, _ = validate_item(bad, chunks_index)
    assert any("source_authority" in e for e in errors)
    assert any("target_doc_ids" in e for e in errors)


def test_rejects_invalid_unanswerable_and_multi_clause_invariants(seed_items, chunks_index):
    bad_unans = copy.deepcopy(seed_items[8])  # q_0009 (unanswerable)
    bad_unans["unanswerable_reason"] = None
    bad_unans["gold_chunk_ids"] = ["nrb_mp_2082_83_ne_c018"]
    errors, _ = validate_item(bad_unans, chunks_index)
    assert any("must set unanswerable_reason" in e for e in errors)
    assert any("must have empty gold_chunk_ids" in e for e in errors)

    bad_multi = copy.deepcopy(seed_items[7])  # q_0008 (multi_clause)
    bad_multi["gold_chunk_ids"] = ["sebon_margin_trading_dir_2082_ne_c003"]
    bad_multi["gold_evidence_quotes"] = [bad_multi["gold_evidence_quotes"][0]]
    errors, _ = validate_item(bad_multi, chunks_index)
    assert any("multi_clause item must have >= 2 gold_chunk_ids" in e for e in errors)


def test_detects_overlap_neighbor_warning(seed_items, chunks_index):
    # Removing c002 from q_0008 acceptable_chunk_ids must trigger overlap-neighbor warning
    q8 = copy.deepcopy(seed_items[7])
    q8["acceptable_chunk_ids"] = []
    errors, warnings = validate_item(q8, chunks_index)
    assert errors == []
    assert any("sebon_margin_trading_dir_2082_ne_c002" in w for w in warnings)


def test_blocks_english_document_leakage_by_default(seed_items, chunks_index):
    # Guardrail 1: nrb_mp_2082_83_en must be rejected by default to prevent monolingual EN leakage
    q3 = copy.deepcopy(seed_items[2])
    q3["acceptable_chunk_ids"] = ["nrb_mp_2082_83_en_c016"]
    errors, _ = validate_item(q3, chunks_index)
    assert any("English document leakage" in e for e in errors)

    # Explicit opt-in for parallel-corpus ablation should allow it cleanly
    errors_ablation, _ = validate_item(q3, chunks_index, allow_english_chunks=True)
    assert errors_ablation == []


def test_validates_romanized_orthographic_variants(seed_items, chunks_index):
    # Guardrail 2: accept natural spelling variants (e.g., 'kati xa' / 'kati cha')
    good = copy.deepcopy(seed_items[8])
    good["query_romanized_variants"] = [
        "Aaja NEPSE ma Nabil Bank ko share price kati xa?",
        "Aja NEPSE ma Nabil ko share rate kati cha?",
    ]
    errors, _ = validate_item(good, chunks_index)
    assert errors == []

    # Reject IAST diacritics and duplicates of query_romanized
    bad = copy.deepcopy(seed_items[8])
    bad["query_romanized_variants"] = [
        "Āja NEPSE ma Nabil ko share price kati cha?",
        bad["query_romanized"],
    ]
    errors, _ = validate_item(bad, chunks_index)
    assert any("IAST diacritics" in e for e in errors)
    assert any("duplicates query_romanized" in e for e in errors)


def test_validates_peer_verifications_for_iaa(seed_items, chunks_index):
    # Guardrail 2: valid IAA peer verification records
    good = copy.deepcopy(seed_items[0])
    good["peer_verifications"] = [
        {
            "annotator_id": "peer_01",
            "verdict": "valid",
            "is_answerable": True,
            "notes": "Verified against Section 3.",
        },
        {
            "annotator_id": "peer_02",
            "verdict": "valid",
            "is_answerable": True,
            "notes": "",
        },
    ]
    errors, _ = validate_item(good, chunks_index)
    assert errors == []

    # Reject duplicate annotator_id and invalid verdict
    bad = copy.deepcopy(seed_items[0])
    bad["peer_verifications"] = [
        {
            "annotator_id": "peer_01",
            "verdict": "maybe",
            "is_answerable": True,
            "notes": "",
        },
        {
            "annotator_id": "peer_01",
            "verdict": "valid",
            "is_answerable": True,
            "notes": "",
        },
    ]
    errors, _ = validate_item(bad, chunks_index)
    assert any("verdict invalid" in e for e in errors)
    assert any("Duplicate annotator_id" in e for e in errors)


def test_enforces_draft_model_provenance_invariant(seed_items, chunks_index):
    # Guardrail 3: human_authored must have draft_model=null
    bad_human = copy.deepcopy(seed_items[0])
    bad_human["draft_model"] = "gemini-2.5-flash"
    errors, _ = validate_item(bad_human, chunks_index)
    assert any("draft_model must be null" in e for e in errors)

    # llm_draft_human_verified must record the drafting model
    bad_llm = copy.deepcopy(seed_items[0])
    bad_llm["creation_method"] = "llm_draft_human_verified"
    bad_llm["draft_model"] = None
    errors, _ = validate_item(bad_llm, chunks_index)
    assert any("draft_model must be a non-empty string" in e for e in errors)

    good_llm = copy.deepcopy(seed_items[0])
    good_llm["creation_method"] = "llm_draft_human_verified"
    good_llm["draft_model"] = "gemini-2.5-flash"
    errors, _ = validate_item(good_llm, chunks_index)
    assert errors == []


def test_require_verified_gate(seed_items, chunks_index):
    unverified = copy.deepcopy(seed_items[0])
    unverified["verified_by_human"] = False
    errors_relaxed, _ = validate_item(unverified, chunks_index, require_verified=False)
    errors_strict, _ = validate_item(unverified, chunks_index, require_verified=True)
    assert errors_relaxed == []
    assert any("verified_by_human must be true" in e for e in errors_strict)
