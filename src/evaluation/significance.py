"""Paired Bootstrap Significance Testing & 95% Confidence Intervals.

Implements non-parametric paired bootstrap resampling (Efron & Tibshirani, 1993;
Berg-Kirkpatrick et al., EMNLP 2012) over per-query retrieval metrics
(``recall@1``, ``recall@5``, ``recall@10``, ``mrr@10``, ``ndcg@10``):

  1. ``bootstrap_ci``: percentile 95% confidence interval ``[ci_low, ci_high]``
     for a single system's mean metric across queries.
  2. ``paired_bootstrap_test``: two-sided paired bootstrap significance test
     comparing System B vs. System A on the exact same query IDs, returning
     observed delta ``mean(B) - mean(A)``, 95% CI on the delta, two-sided
     p-value, and standard significance stars (``***``, ``**``, ``*``, ``ns``).

All resampling uses a fixed ``numpy.random.default_rng(seed)`` for 100%
reproducibility across runs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_N_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SEED = 42


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n_queries: int
    n_resamples: int
    confidence: float


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Two-sided paired bootstrap comparison of System B vs. System A."""

    metric: str
    system_a: str
    system_b: str
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    significance: str
    n_queries: int
    n_resamples: int


def significance_stars(p_value: float) -> str:
    """Format standard paper significance stars for a two-sided p-value."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def extract_per_query_vector(
    per_query_metrics: Mapping[str, Mapping[str, Any]],
    metric_name: str,
    qids: Sequence[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Extract an aligned 1-D float64 vector of per-query metric values."""
    ordered_qids = list(qids) if qids is not None else sorted(per_query_metrics.keys())
    if not ordered_qids:
        raise ValueError("Cannot extract per-query metrics from empty query set.")

    vals: list[float] = []
    for qid in ordered_qids:
        if qid not in per_query_metrics:
            raise KeyError(f"Missing qid={qid!r} in per_query metrics.")
        entry = per_query_metrics[qid]
        metric_dict = entry["metrics"] if "metrics" in entry else entry
        if metric_name not in metric_dict:
            raise KeyError(f"Missing metric {metric_name!r} for qid={qid!r}.")
        vals.append(float(metric_dict[metric_name]))
    return ordered_qids, np.asarray(vals, dtype=np.float64)


def bootstrap_ci(
    scores: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> BootstrapCI:
    """Compute percentile bootstrap confidence interval for the sample mean."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("scores must be a non-empty 1-D sequence.")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples!r}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")

    rng = np.random.default_rng(seed)
    n = arr.size
    # Sample indices in chunks to keep peak RAM small even for large B
    chunk_size = 2000
    boot_means = np.empty(n_resamples, dtype=np.float64)
    pos = 0
    while pos < n_resamples:
        b = min(chunk_size, n_resamples - pos)
        idx = rng.integers(0, n, size=(b, n))
        boot_means[pos : pos + b] = arr[idx].mean(axis=1)
        pos += b

    alpha = 1.0 - confidence
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCI(
        mean=float(arr.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        n_queries=int(n),
        n_resamples=int(n_resamples),
        confidence=float(confidence),
    )


def paired_bootstrap_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    metric: str = "ndcg@10",
    system_a: str = "A",
    system_b: str = "B",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> PairedBootstrapResult:
    """Run a two-sided paired bootstrap significance test for ``mean(B) - mean(A)``.

    Under the null hypothesis H0: E[B - A] = 0, we center the paired differences
    ``d_0 = d - mean(d)`` and compute the fraction of bootstrap resamples where
    ``|mean(d_0*)| >= |mean(d)|`` (with +1/(B+1) Phipson-Smyth finite-sample
    correction so p-values are strictly valid and never exactly 0 when testing
    finite B, capped at 1.0).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or a.size != b.size:
        raise ValueError(
            f"scores_a and scores_b must be non-empty 1-D arrays of equal length, "
            f"got {a.shape} and {b.shape}."
        )
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples!r}")

    diff = b - a
    obs_delta = float(diff.mean())
    centered = diff - obs_delta

    rng = np.random.default_rng(seed)
    n = diff.size
    chunk_size = 2000
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    null_extreme_count = 0

    pos = 0
    while pos < n_resamples:
        bs = min(chunk_size, n_resamples - pos)
        idx = rng.integers(0, n, size=(bs, n))
        boot_deltas[pos : pos + bs] = diff[idx].mean(axis=1)
        null_means = centered[idx].mean(axis=1)
        null_extreme_count += int(np.sum(np.abs(null_means) >= abs(obs_delta) - 1e-12))
        pos += bs

    alpha = 1.0 - confidence
    lo, hi = np.percentile(boot_deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

    if abs(obs_delta) <= 1e-12 and np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        p_val = min(1.0, (null_extreme_count + 1) / (n_resamples + 1))

    return PairedBootstrapResult(
        metric=metric,
        system_a=system_a,
        system_b=system_b,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=obs_delta,
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(p_val),
        significance=significance_stars(p_val),
        n_queries=int(n),
        n_resamples=int(n_resamples),
    )


def cluster_paired_bootstrap_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[str | int],
    *,
    metric: str = "ndcg@10",
    system_a: str = "A",
    system_b: str = "B",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> PairedBootstrapResult:
    """Cluster-robust two-sided paired bootstrap test over grouped items.

    Resamples whole clusters (e.g., gold-chunk connected components or unique
    question IDs across query scripts) with replacement so shared statutory
    evidence does not understate sampling variance.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or a.size != b.size:
        raise ValueError("scores_a and scores_b must be non-empty 1-D arrays of equal length.")
    if len(cluster_ids) != a.size:
        raise ValueError(
            f"cluster_ids length ({len(cluster_ids)}) must match scores length ({a.size})."
        )
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples!r}")

    diff = b - a
    obs_delta = float(diff.mean())

    # Aggregate query differences and counts per deterministic cluster order
    cluster_order: list[str | int] = []
    cluster_to_idx: dict[str | int, int] = {}
    for cid in cluster_ids:
        if cid not in cluster_to_idx:
            cluster_to_idx[cid] = len(cluster_order)
            cluster_order.append(cid)

    g_count = len(cluster_order)
    c_sums = np.zeros(g_count, dtype=np.float64)
    c_sizes = np.zeros(g_count, dtype=np.float64)
    for val, cid in zip(diff, cluster_ids, strict=True):
        gi = cluster_to_idx[cid]
        c_sums[gi] += float(val)
        c_sizes[gi] += 1.0

    # Null-centered cluster sums: sum_g (S_g - m_g * obs_delta) == 0
    c_null_sums = c_sums - c_sizes * obs_delta

    rng = np.random.default_rng(seed)
    chunk_size = 2000
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    null_extreme_count = 0

    pos = 0
    while pos < n_resamples:
        bs = min(chunk_size, n_resamples - pos)
        idx = rng.integers(0, g_count, size=(bs, g_count))
        denom = c_sizes[idx].sum(axis=1)
        boot_deltas[pos : pos + bs] = c_sums[idx].sum(axis=1) / denom
        null_means = c_null_sums[idx].sum(axis=1) / denom
        null_extreme_count += int(np.sum(np.abs(null_means) >= abs(obs_delta) - 1e-12))
        pos += bs

    alpha = 1.0 - confidence
    lo, hi = np.percentile(boot_deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

    if abs(obs_delta) <= 1e-12 and np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        p_val = min(1.0, (null_extreme_count + 1) / (n_resamples + 1))

    return PairedBootstrapResult(
        metric=metric,
        system_a=system_a,
        system_b=system_b,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=obs_delta,
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(p_val),
        significance=significance_stars(p_val),
        n_queries=int(a.size),
        n_resamples=int(n_resamples),
    )


def holm_bonferroni_correction(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        scaled = (m - rank_idx) * p_val
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def wilson_score_ci(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute two-sided Wilson score binomial confidence interval (default 95%)."""
    if total <= 0 or not (0 <= successes <= total):
        raise ValueError(f"Invalid binomial counts successes={successes}, total={total}")
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(X <= k) for X ~ Binomial(n, p)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(0, k + 1):
        log_pmf = (
            log_n
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            + i * log_p
            + (n - i) * log_q
        )
        total += math.exp(log_pmf)
    return min(1.0, total)


def clopper_pearson_ci(
    successes: int,
    total: int,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Compute exact two-sided Clopper-Pearson binomial confidence interval."""
    if total <= 0 or not (0 <= successes <= total):
        raise ValueError(f"Invalid binomial counts successes={successes}, total={total}")
    alpha = 1.0 - confidence

    if successes == 0:
        lo = 0.0
    elif successes == total:
        lo = (alpha / 2.0) ** (1.0 / total)
    else:
        # Solve P(X >= successes | p = lo) = alpha / 2 => 1 - P(X <= successes - 1) = alpha / 2
        target_cdf = 1.0 - alpha / 2.0
        low_b, high_b = 0.0, 1.0
        for _ in range(64):
            mid = 0.5 * (low_b + high_b)
            if _binom_cdf(successes - 1, total, mid) > target_cdf:
                low_b = mid
            else:
                high_b = mid
        lo = 0.5 * (low_b + high_b)

    if successes == total:
        hi = 1.0
    elif successes == 0:
        hi = 1.0 - (alpha / 2.0) ** (1.0 / total)
    else:
        # Solve P(X <= successes | p = hi) = alpha / 2
        target_cdf = alpha / 2.0
        low_b, high_b = 0.0, 1.0
        for _ in range(64):
            mid = 0.5 * (low_b + high_b)
            if _binom_cdf(successes, total, mid) > target_cdf:
                low_b = mid
            else:
                high_b = mid
        hi = 0.5 * (low_b + high_b)

    return (lo, hi)
