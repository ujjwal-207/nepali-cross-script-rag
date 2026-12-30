"""Unit tests for Day 21A Research Ablation metrics (src/evaluation/ablation_metrics.py)."""

from __future__ import annotations

import math

import pytest

from src.evaluation.ablation_metrics import (
    compare_orthographic_systems,
    compute_query_orthographic_stability,
    evaluate_leakage_ablation,
    evaluate_orthographic_robustness,
)


def _sample_eval_items() -> list[dict]:
    return [
        {
            "qid": "q_mp",
            "question_type": "numerical",
            "evidence_mode": "single",
            "source_authority": "NRB",
            "gold_chunk_ids": ["nrb_mp_2082_83_ne_c010"],
            "acceptable_chunk_ids": [],
            "query_romanized": "base mp query",
            "query_romanized_variants": ["var1 mp query", "var2 mp query"],
        },
        {
            "qid": "q_other",
            "question_type": "factual",
            "evidence_mode": "single",
            "source_authority": "SEBON",
            "gold_chunk_ids": ["sebon_act_ne_c002"],
            "acceptable_chunk_ids": [],
            "query_romanized": "base sebon query",
            "query_romanized_variants": ["var1 sebon query", "var2 sebon query"],
        },
        {
            "qid": "q_unans",
            "question_type": "unanswerable",
            "evidence_mode": "none",
            "source_authority": "NEPSE",
            "gold_chunk_ids": [],
            "acceptable_chunk_ids": [],
            "query_romanized": "live price?",
            "query_romanized_variants": ["live price v1?", "live price v2?"],
        },
    ]


def test_orthographic_stability_identical_rankings() -> None:
    item = _sample_eval_items()[0]
    r = ["nrb_mp_2082_83_ne_c010", "c2", "c3", "c4", "c5"]
    res = compute_query_orthographic_stability(item, [r, r, r])
    assert res["ndcg_mean"] == pytest.approx(1.0)
    assert res["ndcg_min"] == pytest.approx(1.0)
    assert res["ndcg_std"] == pytest.approx(0.0)
    assert res["ndcg_var"] == pytest.approx(0.0)
    assert res["ndcg_range"] == pytest.approx(0.0)
    assert res["top1_flip"] == 0.0
    assert res["top1_pairwise_flip_rate"] == 0.0
    assert res["top5_jaccard_mean"] == pytest.approx(1.0)


def test_orthographic_stability_flip_and_variance() -> None:
    item = _sample_eval_items()[0]
    r_base = ["nrb_mp_2082_83_ne_c010", "c2", "c3", "c4", "c5"]  # ndcg=1.0
    r_v1 = ["c2", "nrb_mp_2082_83_ne_c010", "c3", "c4", "c5"]  # ndcg=1/log2(3)
    r_v2 = ["c9", "c8", "c7", "c6", "c5"]  # ndcg=0.0
    res = compute_query_orthographic_stability(item, [r_base, r_v1, r_v2])

    expected_v1 = 1.0 / math.log2(3)
    assert res["ndcg_max"] == pytest.approx(1.0)
    assert res["ndcg_min"] == pytest.approx(0.0)
    assert res["ndcg_range"] == pytest.approx(1.0)
    assert res["ndcg_mean"] == pytest.approx((1.0 + expected_v1 + 0.0) / 3.0)
    assert res["top1_flip"] == 1.0
    assert res["top1_pairwise_flip_rate"] == pytest.approx(1.0)
    assert 0.0 < res["top5_jaccard_mean"] < 1.0


def test_evaluate_and_compare_orthographic_skips_unanswerable() -> None:
    items = _sample_eval_items()
    sys_a = {
        "q_mp": [
            ["c2", "nrb_mp_2082_83_ne_c010"],
            ["c3", "c4"],
            ["c5", "c6"],
        ],
        "q_other": [
            ["c2", "sebon_act_ne_c002"],
            ["c3", "c4"],
            ["c5", "c6"],
        ],
    }
    sys_b = {
        "q_mp": [
            ["nrb_mp_2082_83_ne_c010", "c2"],
            ["nrb_mp_2082_83_ne_c010", "c2"],
            ["nrb_mp_2082_83_ne_c010", "c2"],
        ],
        "q_other": [
            ["sebon_act_ne_c002", "c2"],
            ["sebon_act_ne_c002", "c2"],
            ["sebon_act_ne_c002", "c2"],
        ],
    }
    res_a = evaluate_orthographic_robustness(items, sys_a, n_resamples=200, seed=42)
    res_b = evaluate_orthographic_robustness(items, sys_b, n_resamples=200, seed=42)
    assert res_a["n_queries"] == 2  # q_unans skipped
    assert res_b["summary"]["ndcg_mean"]["mean"] == pytest.approx(1.0)
    assert res_b["summary"]["top1_flip"]["mean"] == pytest.approx(0.0)

    comp = compare_orthographic_systems(
        res_a, res_b, system_a="A", system_b="B", n_resamples=200, seed=42
    )
    assert comp["ndcg_mean"]["delta"] > 0.0
    assert comp["top1_flip"]["delta"] < 0.0


def test_evaluate_leakage_ablation_hijack_and_parallel_doc_inflation() -> None:
    items = _sample_eval_items()
    chunk_meta = {
        "nrb_mp_2082_83_ne_c010": {"doc_id": "nrb_mp_2082_83_ne", "language": "ne"},
        "nrb_mp_2082_83_en_c005": {"doc_id": "nrb_mp_2082_83_en", "language": "en"},
        "sebon_act_ne_c002": {"doc_id": "sebon_act_ne", "language": "ne"},
        "other_ne_c001": {"doc_id": "other_ne", "language": "ne"},
    }
    # Under ne_only: q_mp misses the MP doc, q_other hits rank 1
    rankings_ne = {
        "q_mp": ["other_ne_c001", "sebon_act_ne_c002"],
        "q_other": ["sebon_act_ne_c002", "other_ne_c001"],
    }
    # Under all_langs: EN chunk hijacks rank 1 of BOTH queries!
    # - For q_mp: EN chunk steals rank 1 -> parallel-equiv doc_hit@1 jumps 0 -> 1!
    # - For q_other: EN chunk is a false-positive distractor -> Nepali gold drops rank 1 -> 2!
    rankings_all = {
        "q_mp": ["nrb_mp_2082_83_en_c005", "other_ne_c001"],
        "q_other": ["nrb_mp_2082_83_en_c005", "sebon_act_ne_c002"],
    }
    res = evaluate_leakage_ablation(
        items, rankings_ne, rankings_all, chunk_meta, n_resamples=200, seed=42
    )

    mp_sub = res["subsets"]["parallel_mp_queries"]
    assert mp_sub["n_queries"] == 1
    assert mp_sub["english_chunk_hijack_under_all_langs"]["en_in_top1_rate"]["mean"] == pytest.approx(1.0)
    assert mp_sub["parallel_equivalent_doc_level"]["ne_only"]["doc_hit@1"]["mean"] == pytest.approx(0.0)
    assert mp_sub["parallel_equivalent_doc_level"]["all_langs_parallel_equiv"]["doc_hit@1"]["mean"] == pytest.approx(1.0)

    non_mp = res["subsets"]["non_mp_queries"]
    assert non_mp["n_queries"] == 1
    assert non_mp["english_chunk_hijack_under_all_langs"]["en_in_top1_rate"]["mean"] == pytest.approx(1.0)
    assert non_mp["strict_nepali_gold"]["ne_only"]["recall@1"]["mean"] == pytest.approx(1.0)
    assert non_mp["strict_nepali_gold"]["all_langs"]["recall@1"]["mean"] == pytest.approx(0.0)
