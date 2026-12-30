"""Unit tests for src.evaluation.significance (paired bootstrap & 95% CIs)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.significance import (
    bootstrap_ci,
    clopper_pearson_ci,
    cluster_paired_bootstrap_test,
    extract_per_query_vector,
    holm_bonferroni_correction,
    paired_bootstrap_test,
    significance_stars,
    wilson_score_ci,
)


def test_bootstrap_ci_reproducible_and_brackets_mean():
    scores = [0.0, 0.5, 1.0, 1.0, 0.8, 0.2, 0.9, 1.0, 0.6, 0.7]
    ci1 = bootstrap_ci(scores, n_resamples=2000, seed=42)
    ci2 = bootstrap_ci(scores, n_resamples=2000, seed=42)

    assert ci1 == ci2
    assert ci1.mean == pytest.approx(np.mean(scores))
    assert ci1.ci_low < ci1.mean < ci1.ci_high
    assert ci1.n_queries == len(scores)


def test_paired_bootstrap_detects_clear_improvement():
    rng = np.random.default_rng(7)
    a = rng.uniform(0.1, 0.4, size=100)
    b = a + 0.35

    res = paired_bootstrap_test(a, b, metric="ndcg@10", system_a="BM25", system_b="BGE-M3", n_resamples=2000, seed=42)
    assert res.delta == pytest.approx(0.35, abs=1e-6)
    assert res.ci_low > 0.3
    assert res.ci_high < 0.4
    assert res.p_value < 0.001
    assert res.significance == "***"


def test_paired_bootstrap_identical_systems_return_p_one():
    scores = [0.2, 0.5, 0.8, 1.0, 0.0]
    res = paired_bootstrap_test(scores, scores, n_resamples=1000, seed=42)
    assert res.delta == pytest.approx(0.0)
    assert res.p_value == pytest.approx(1.0)
    assert res.significance == "ns"


def test_extract_per_query_vector_aligns_qids_and_validates():
    per_q = {
        "q2": {"metrics": {"ndcg@10": 0.8}},
        "q1": {"metrics": {"ndcg@10": 0.4}},
    }
    qids, vec = extract_per_query_vector(per_q, "ndcg@10")
    assert qids == ["q1", "q2"]
    assert vec.tolist() == pytest.approx([0.4, 0.8])

    with pytest.raises(KeyError, match="Missing qid"):
        extract_per_query_vector(per_q, "ndcg@10", qids=["q1", "q3"])


def test_significance_stars_thresholds():
    assert significance_stars(0.0005) == "***"
    assert significance_stars(0.005) == "**"
    assert significance_stars(0.04) == "*"
    assert significance_stars(0.12) == "ns"


def test_cluster_paired_bootstrap_matches_singleton_and_widens_on_cloned_clusters():
    rng = np.random.default_rng(11)
    a = rng.uniform(0.2, 0.5, size=40)
    b = a + rng.normal(0.12, 0.15, size=40)
    singleton_clusters = [f"c_{i}" for i in range(40)]

    iid = paired_bootstrap_test(a, b, n_resamples=4000, seed=42)
    cl_single = cluster_paired_bootstrap_test(a, b, singleton_clusters, n_resamples=4000, seed=42)
    assert cl_single.delta == pytest.approx(iid.delta)
    assert cl_single.ci_low == pytest.approx(iid.ci_low)
    assert cl_single.ci_high == pytest.approx(iid.ci_high)
    assert cl_single.p_value == pytest.approx(iid.p_value)

    # Repeating every query 3x inside the same cluster (like 3 scripts per qid)
    # should NOT artificially shrink the cluster-bootstrap CI relative to 40 clusters.
    a3 = np.repeat(a, 3)
    b3 = np.repeat(b, 3)
    c3 = [f"c_{i}" for i in range(40) for _ in range(3)]
    cl_rep = cluster_paired_bootstrap_test(a3, b3, c3, n_resamples=4000, seed=42)
    assert (cl_rep.ci_high - cl_rep.ci_low) == pytest.approx(iid.ci_high - iid.ci_low, rel=1e-6)


def test_holm_bonferroni_monotonic_and_bounded():
    raw = [0.04, 0.001, 0.015, 0.25]
    adj = holm_bonferroni_correction(raw)
    assert adj[1] == pytest.approx(0.004)  # 4 * 0.001
    assert adj[2] == pytest.approx(0.045)  # 3 * 0.015
    assert adj[0] == pytest.approx(0.080)  # 2 * 0.04
    assert adj[3] == pytest.approx(0.250)  # 1 * 0.25


def test_wilson_and_clopper_pearson_exact_intervals():
    cp_lo, cp_hi = clopper_pearson_ci(24, 24)
    assert cp_hi == 1.0
    assert cp_lo == pytest.approx(0.025 ** (1.0 / 24.0), abs=1e-6)

    cp49_lo, cp49_hi = clopper_pearson_ci(49, 50)
    w49_lo, w49_hi = wilson_score_ci(49, 50)
    assert 0.88 < cp49_lo < 0.90 and 0.99 < cp49_hi < 1.0
    assert 0.89 < w49_lo < 0.91 and 0.99 < w49_hi < 1.0
