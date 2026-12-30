"""Unit tests for pre-triage auditor and interactive review backend."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from src.evaluation.draft_triage import audit_draft_item, build_triage_queue
from src.evaluation.eval_schema import validate_jsonl_file
from src.evaluation.review_app import ReviewStore, create_server

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DRAFT_PATH = Path("data/eval/draft_qa.jsonl")
SEED_PATH = Path("data/eval/seed_10.jsonl")


def test_audit_draft_item_flags_awkward_romanized_and_missing_context() -> None:
    bad_item = {
        "qid": "q_9999",
        "query_english": "Is it required to submit within 15 days?",
        "query_romanized": "world mudrasphiti parchdain?",
        "question_type": "factual",
        "difficulty": "easy",
        "source_authority": "NRB",
        "target_doc_ids": ["nrb_mp_2082_83_ne"],
        "gold_chunk_ids": ["nrb_mp_2082_83_ne_c018"],
        "gold_evidence_quotes": [{"chunk_id": "nrb_mp_2082_83_ne_c018", "quote": "छोटो उद्धरण"}],
    }
    res = audit_draft_item(bad_item)
    assert "missing_doc_context" in res["flags"]
    assert "awkward_romanized" in res["flags"]
    assert "yes_no_question" in res["flags"]
    assert "short_query" in res["flags"]
    assert "short_quote" in res["flags"]
    assert res["tier"] == "low"


def test_build_triage_queue_covers_all_drafts_and_interleaves() -> None:
    drafts = [
        json.loads(l)
        for l in DRAFT_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    triage = build_triage_queue(drafts)
    assert triage["total_drafts"] == len(drafts)
    assert len(triage["ordered_qids"]) == len(drafts)
    assert len(set(triage["ordered_qids"])) == len(drafts)
    # First 5 items should include NRB, SEBON, and NEPSE
    first_5_sources = {triage["items"][q]["source_authority"] for q in triage["ordered_qids"][:5]}
    assert first_5_sources == {"NRB", "SEBON", "NEPSE"}


def test_review_store_lifecycle_and_strict_verified_validation(tmp_path: Path) -> None:
    state_path = tmp_path / "review_state.json"
    out_path = tmp_path / "verified_part1.jsonl"
    triage_path = tmp_path / "triage.json"

    store = ReviewStore(
        chunks_path=CHUNKS_PATH,
        draft_path=DRAFT_PATH,
        seed_path=SEED_PATH,
        state_path=state_path,
        verified_output_path=out_path,
        triage_report_path=triage_path,
        target_verified=150,
        include_seed=True,
    )

    # Initialized with seed_10 (10 verified)
    s0 = store.get_state_summary()
    assert s0["seed_count"] == 10
    assert s0["total_verified"] == 10
    assert out_path.exists()

    first_qid = s0["next_pending_qid"]
    detail = store.get_item_detail(first_qid)
    assert detail is not None
    assert len(detail["chunks"]) == 1

    # Reject approval if reviewer introduces IAST diacritics
    bad_edit = dict(detail["item"])
    bad_edit["query_romanized"] = "Nāgarikatā ra śeyar ko niyam ke ho?"
    ok, res = store.record_decision(qid=first_qid, action="approve", item=bad_edit)
    assert not ok
    assert any("IAST" in e for e in res["errors"])

    # Approve with valid Romanized orthographic variant
    good_edit = dict(detail["item"])
    good_edit["query_romanized_variants"] = [good_edit["query_romanized"] + " please"]
    ok, res = store.record_decision(qid=first_qid, action="approve", item=good_edit)
    assert ok, f"Unexpected errors: {res}"
    assert res["state"]["total_verified"] == 11
    assert res["state"]["with_romanized_variants"] == 1

    # Validate output JSONL with --require-verified equivalent
    report = validate_jsonl_file(out_path, chunks_path=CHUNKS_PATH, require_verified=True)
    assert report.is_valid, f"Validation errors: {report.errors}"
    assert report.total_items == 11

    # Discard second item and verify state persists across store reload
    second_qid = res["state"]["next_pending_qid"]
    ok2, _ = store.record_decision(qid=second_qid, action="discard", reason="ambiguous")
    assert ok2

    reloaded = ReviewStore(
        chunks_path=CHUNKS_PATH,
        draft_path=DRAFT_PATH,
        seed_path=SEED_PATH,
        state_path=state_path,
        verified_output_path=out_path,
        triage_report_path=triage_path,
        target_verified=150,
        include_seed=True,
    )
    s_reload = reloaded.get_state_summary()
    assert s_reload["total_verified"] == 11
    assert s_reload["discarded"] == 1


def test_review_http_server_endpoints(tmp_path: Path) -> None:
    store = ReviewStore(
        chunks_path=CHUNKS_PATH,
        draft_path=DRAFT_PATH,
        seed_path=SEED_PATH,
        state_path=tmp_path / "review_state.json",
        verified_output_path=tmp_path / "verified_part1.jsonl",
        triage_report_path=tmp_path / "triage.json",
    )
    server = create_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "NEPSE Cross-Script RAG — Evaluation Review" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            state = json.loads(resp.read().decode("utf-8"))
            assert state["total_verified"] == 10
            qid = state["next_pending_qid"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/item/{qid}") as resp:
            detail = json.loads(resp.read().decode("utf-8"))
            assert detail["qid"] == qid
            assert detail["chunks"][0]["text"]
    finally:
        server.shutdown()
        server.server_close()
