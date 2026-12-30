"""Unit tests for Generation Metrics & LLM-as-a-Judge."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from src.evaluation.generation_metrics import (
    LLMJudge,
    aggregate_generation_metrics,
    compute_judge_human_agreement,
    compute_query_citation_metrics,
    export_manual_validation_csv,
    parse_judge_json,
    select_manual_validation_sample,
)
from src.generation.rag_pipeline import SchemaValidationError


def test_citation_metrics_single_multi_acceptable_and_hallucinated() -> None:
    # Perfect single-clause match
    s1 = compute_query_citation_metrics(
        verified_citations=["c1"],
        hallucinated_citations=[],
        retrieved_chunk_ids=["c1", "c2"],
        gold_chunk_ids=["c1"],
    )
    assert s1.citation_precision == 1.0
    assert s1.citation_recall == 1.0
    assert s1.citation_f1 == 1.0
    assert s1.gold_in_context is True
    assert s1.has_hallucinated_citation is False
    assert s1.false_refusal is False

    # Multi-clause: 1 of 2 gold cited + 1 hallucinated chunk
    s2 = compute_query_citation_metrics(
        verified_citations=["c1"],
        hallucinated_citations=["fake_c99"],
        retrieved_chunk_ids=["c1", "c2", "c3"],
        gold_chunk_ids=["c1", "c2"],
    )
    assert s2.citation_precision == 0.5  # 1 relevant / (1 verified + 1 hallucinated)
    assert s2.citation_recall == 0.5  # 1 / 2 gold
    assert s2.citation_f1 == 0.5
    assert s2.has_hallucinated_citation is True

    # Acceptable chunk credited when include_acceptable=True
    s3 = compute_query_citation_metrics(
        verified_citations=["c_acc"],
        hallucinated_citations=[],
        retrieved_chunk_ids=["c_acc", "c9"],
        gold_chunk_ids=["c_gold"],
        acceptable_chunk_ids=["c_acc"],
        include_acceptable=True,
    )
    assert s3.citation_precision == 1.0
    assert s3.citation_recall == 1.0
    assert s3.gold_in_context is True

    # Unanswerable query properly refused
    s4 = compute_query_citation_metrics(
        verified_citations=[],
        hallucinated_citations=[],
        retrieved_chunk_ids=["c1", "c2"],
        gold_chunk_ids=[],
        is_refusal=True,
        is_unanswerable=True,
    )
    assert s4.is_unanswerable is True
    assert s4.refusal_correct is True
    assert s4.false_refusal is None


def test_aggregate_generation_metrics_stratified() -> None:
    records = [
        {
            "qid": "q1",
            "script": "devanagari",
            "question_type": "numerical",
            "gold_chunk_ids": ["c1"],
            "acceptable_chunk_ids": [],
            "generation": {
                "verified_citations": ["c1"],
                "hallucinated_citations": [],
                "retrieved_chunk_ids": ["c1", "c2"],
                "is_refusal": False,
                "latency_ms": 1000.0,
                "prompt_tokens": 200,
                "completion_tokens": 50,
                "total_tokens": 250,
                "error": None,
            },
            "judge": {"faithfulness": 5, "answer_correctness": 5, "error": None},
        },
        {
            "qid": "q2",
            "script": "english",
            "question_type": "unanswerable",
            "gold_chunk_ids": [],
            "acceptable_chunk_ids": [],
            "expected_unanswerable": True,
            "generation": {
                "verified_citations": [],
                "hallucinated_citations": [],
                "retrieved_chunk_ids": ["c3"],
                "is_refusal": True,
                "latency_ms": 2000.0,
                "prompt_tokens": 180,
                "completion_tokens": 20,
                "total_tokens": 200,
                "error": None,
            },
            "judge": {"faithfulness": 5, "answer_correctness": 5, "error": None},
        },
        {
            "qid": "q3",
            "script": "english",
            "question_type": "factual",
            "gold_chunk_ids": ["c4"],
            "acceptable_chunk_ids": [],
            "generation": {"error": "rate limit"},
        },
    ]
    agg = aggregate_generation_metrics(records)
    ov = agg["overall"]
    assert ov["total_queries"] == 3
    assert ov["valid_queries"] == 2
    assert ov["num_errors"] == 1
    assert ov["citation_precision"] == 1.0
    assert ov["citation_recall"] == 1.0
    assert ov["refusal_accuracy"] == 1.0
    assert ov["avg_faithfulness"] == 5.0
    assert ov["avg_answer_correctness"] == 5.0
    assert ov["total_tokens"] == 450
    assert "devanagari" in agg["by_script"]
    assert "english" in agg["by_script"]
    assert "unanswerable" in agg["by_question_type"]


def test_parse_judge_json_valid_and_invalid() -> None:
    f, c, fr, cr = parse_judge_json(
        '{"faithfulness": 5, "answer_correctness": 4, "faithfulness_reason": "Grounded", "correctness_reason": "Minor omission"}'
    )
    assert (f, c, fr, cr) == (5, 4, "Grounded", "Minor omission")

    with pytest.raises(SchemaValidationError):
        parse_judge_json('{"faithfulness": 6, "answer_correctness": 4}')

    with pytest.raises(SchemaValidationError):
        parse_judge_json('{"faithfulness": true, "answer_correctness": 4}')


def test_llm_judge_gemini_and_manual_export(tmp_path: Path) -> None:
    def fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        return (
            200,
            {},
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "faithfulness": 5,
                                            "answer_correctness": 5,
                                            "faithfulness_reason": "Fully supported.",
                                            "correctness_reason": "Matches gold answer.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 300,
                    "candidatesTokenCount": 40,
                    "totalTokenCount": 340,
                },
            },
        )

    judge = LLMJudge(provider="gemini", api_key="test_key", transport=fake_transport)
    score = judge.evaluate(
        query="What is the bank rate?",
        model_answer="The bank rate is 6.0% [c1].",
        context_chunks=[{"chunk_id": "c1", "text": "Bank rate is 6.0%."}],
        gold_answer="The bank rate is 6.0%.",
        key_facts=["Bank rate is 6.0%"],
    )
    assert score.error is None
    assert score.faithfulness == 5
    assert score.answer_correctness == 5
    assert score.total_tokens == 340

    # Stratified sampling + CSV export
    recs = [
        {
            "qid": f"q_{i}",
            "script": ("devanagari", "romanized", "english")[i % 3],
            "question_type": ("numerical", "factual", "unanswerable")[i % 3],
            "gold_answer": "ans",
            "gold_chunk_ids": ["c1"],
            "generation": {
                "query": f"Q {i}",
                "answer": "A",
                "verified_citations": ["c1"],
                "hallucinated_citations": [],
                "is_refusal": False,
                "error": None,
            },
            "judge": score.to_dict(),
        }
        for i in range(60)
    ]
    sample = select_manual_validation_sample(recs, sample_size=15, seed=42)
    assert len(sample) == 15

    csv_path = tmp_path / "manual_50.csv"
    export_manual_validation_csv(sample, csv_path)
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 15
    assert rows[0]["judge_faithfulness"] == "5"
    assert rows[0]["human_faithfulness"] == ""


def test_compute_judge_human_agreement() -> None:
    res = compute_judge_human_agreement(
        judge_scores=[5, 5, 4, 2, 1],
        human_scores=[5, 4, 4, 2, 1],
    )
    assert res["exact_agreement"] == 0.8
    assert res["within_1_agreement"] == 1.0
    assert res["binary_cohens_kappa"] == 1.0
    assert res["pearson_r"] > 0.95


def test_e2e_answer_correctness_penalizes_excused_false_refusals() -> None:
    records = [
        # Answerable false refusal that judge excused with C=5 -> E2E must be 1
        {
            "script": "english",
            "question_type": "factual",
            "gold_chunk_ids": ["c1"],
            "expected_unanswerable": False,
            "generation": {
                "verified_citations": [],
                "hallucinated_citations": [],
                "retrieved_chunk_ids": ["c9"],
                "is_refusal": True,
                "latency_ms": 100.0,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
            "judge": {"faithfulness": 5, "answer_correctness": 5, "error": None},
        },
        # Unanswerable correct refusal with C=5 -> E2E stays 5
        {
            "script": "english",
            "question_type": "unanswerable",
            "gold_chunk_ids": [],
            "expected_unanswerable": True,
            "generation": {
                "verified_citations": [],
                "hallucinated_citations": [],
                "retrieved_chunk_ids": ["c9"],
                "is_refusal": True,
                "latency_ms": 100.0,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
            "judge": {"faithfulness": 5, "answer_correctness": 5, "error": None},
        },
    ]
    agg = aggregate_generation_metrics(records)
    ov = agg["overall"]
    assert ov["avg_answer_correctness"] == 5.0
    assert ov["avg_e2e_answer_correctness"] == 3.0
    assert ov["e2e_correct_rate_ge4"] == 0.5
    assert ov["judge_refusal_excused_count"] == 1
