"""Unit tests for Peer IAA toolkit (src/evaluation/peer_iaa.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.peer_iaa import (
    cohens_kappa,
    compute_peer_iaa_summary,
    export_blind_csv,
    export_standalone_html,
    fleiss_kappa,
    load_peer_submission,
    sample_peer_iaa_subset,
    validate_peer_record,
)


def test_cohens_kappa_known_values() -> None:
    assert cohens_kappa([True, True, False, False], [True, True, False, False]) == pytest.approx(1.0)
    # 2x2 table: TP=20, FP=5, FN=10, TN=15 -> p_o=35/50=0.70, p_e=(25/50)*(30/50)+(25/50)*(20/50)=0.50 -> kappa=0.40
    a = [True] * 25 + [False] * 25
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert cohens_kappa(a, b, labels=[False, True]) == pytest.approx(0.4)


def test_fleiss_kappa_perfect_and_partial() -> None:
    perfect = [[True, True, True], [False, False, False], [True, True, True]]
    assert fleiss_kappa(perfect, labels=[False, True]) == pytest.approx(1.0)

    # Known partial agreement: 2 raters, 4 items -> matches Fleiss formula
    partial = [
        ["valid", "valid"],
        ["valid", "needs_revision"],
        ["invalid", "invalid"],
        ["needs_revision", "needs_revision"],
    ]
    k = fleiss_kappa(partial, labels=["valid", "needs_revision", "invalid"])
    assert 0.5 < k < 1.0


def test_sample_peer_iaa_subset_stratified_and_deterministic() -> None:
    items = [
        {"qid": f"q_{i:03d}", "question_type": qt}
        for i, qt in enumerate(
            ["factual"] * 40 + ["numerical"] * 40 + ["unanswerable"] * 20, start=1
        )
    ]
    s1 = sample_peer_iaa_subset(items, n_items=20, seed=42)
    s2 = sample_peer_iaa_subset(items, n_items=20, seed=42)
    assert [x["qid"] for x in s1] == [x["qid"] for x in s2]
    assert len(s1) == 20
    assert sum(1 for x in s1 if x["question_type"] == "unanswerable") == 4
    assert sum(1 for x in s1 if x["question_type"] == "factual") == 8
    assert sum(1 for x in s1 if x["question_type"] == "numerical") == 8


def test_validate_peer_record_and_roundtrip(tmp_path: Path) -> None:
    rec = validate_peer_record(
        {"annotator_id": "Peer_1", "verdict": "VALID", "is_answerable": "yes", "notes": " looks good "}
    )
    assert rec == {
        "annotator_id": "peer_1",
        "verdict": "valid",
        "is_answerable": True,
        "notes": "looks good",
    }
    with pytest.raises(ValueError):
        validate_peer_record({"annotator_id": "bad id!", "verdict": "valid", "is_answerable": True})

    blind = [
        {
            "qid": "q_001",
            "source_authority": "NRB",
            "query_devanagari": "प्रश्न",
            "query_romanized": "prashna",
            "query_english": "question",
            "evidence_passages": [{"chunk_id": "c1", "doc_id": "d1", "page": 1, "text": "पाठ"}],
            "proposed_answer_en": "ans",
            "proposed_answer_ne": "उत्तर",
        }
    ]
    csv_path = export_blind_csv(blind, tmp_path / "blind.csv")
    html_path = export_standalone_html(blind, tmp_path / "review.html")
    assert csv_path.exists()
    assert html_path.exists()
    assert "q_001" in html_path.read_text(encoding="utf-8")

    # Round-trip JSON submission & IAA summary
    p1 = tmp_path / "p1.json"
    p2 = tmp_path / "p2.json"
    p1.write_text(
        json.dumps(
            {
                "annotator_id": "peer_1",
                "records": [
                    {"qid": "q_001", "annotator_id": "peer_1", "verdict": "valid", "is_answerable": True, "notes": ""},
                    {"qid": "q_002", "annotator_id": "peer_1", "verdict": "valid", "is_answerable": False, "notes": ""},
                ],
            }
        ),
        encoding="utf-8",
    )
    p2.write_text(
        json.dumps(
            {
                "annotator_id": "peer_2",
                "records": [
                    {"qid": "q_001", "annotator_id": "peer_2", "verdict": "valid", "is_answerable": True, "notes": ""},
                    {"qid": "q_002", "annotator_id": "peer_2", "verdict": "valid", "is_answerable": False, "notes": ""},
                ],
            }
        ),
        encoding="utf-8",
    )
    subs = {
        "peer_1": {r["qid"]: r for r in load_peer_submission(p1)},
        "peer_2": {r["qid"]: r for r in load_peer_submission(p2)},
    }
    eval_by_qid = {
        "q_001": {"qid": "q_001", "question_type": "factual"},
        "q_002": {"qid": "q_002", "question_type": "unanswerable"},
    }
    summary = compute_peer_iaa_summary(eval_by_qid, subs)
    assert summary["vs_primary_author"]["peer_1"]["answerability_cohens_kappa"] == pytest.approx(1.0)
    assert summary["peer_vs_peer"]["peer_1__vs__peer_2"]["verdict_cohens_kappa"] == pytest.approx(1.0)
    assert summary["fleiss_kappa"]["answerability_fleiss_kappa"] == pytest.approx(1.0)
