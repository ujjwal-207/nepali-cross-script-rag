#!/usr/bin/env python3
"""Audit Qwen-Drafter Sensitivity / Circularity on Frozen test.jsonl Logs.

Because 43 of the 206 answerable test.jsonl items (52/289 overall) were
originally drafted by ``groq/qwen/qwen3.8-27b`` before human verification, and
``qwen/qwen3.8-27b`` is also used as (a) the Romanized query normalizer and
(b) one of the two evaluated RAG generators, this script performs a rigorous
difference-in-differences audit against the 163 non-Qwen-drafted answerable
test items (22 ``human_authored`` + 141 ``groq/openai/gpt-oss-120b``):

  1. Retrieval Query-Normalization Affinity Test:
     Compares per-item paired differences ``Norm_Romanized - Native_Devanagari``
     (and ``Norm_Romanized - Raw_Romanized``) between Qwen-drafted (n=43) and
     Non-Qwen-drafted (n=163) items (plus single-clause-only control to remove
     multi-clause difficulty confounding).
  2. RAG Generation Self-Preference Test:
     Clusters end-to-end judged outputs (618 answerable query-script pairs) by
     ``qid`` (n=206 items, averaged across all 3 scripts) and compares paired
     ``Qwen 3.8 27B - Gemini 3.5 Flash Lite`` differences on Citation F1,
     E2E Answer Correctness, and Faithfulness across Qwen-drafted vs.
     Non-Qwen-drafted items.

Uses 10,000-iteration non-parametric bootstrap 95% CIs and two-sided
permutation p-values (seed=42). Outputs ``results/drafter_bias_audit_test.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from tabulate import tabulate

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.significance import bootstrap_ci, extract_per_query_vector


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def two_sample_diff_test(
    group_a: list[float],
    group_b: list[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute E[A] - E[B] with 95% bootstrap CI and two-sided permutation p-value."""
    arr_a = np.asarray(group_a, dtype=np.float64)
    arr_b = np.asarray(group_b, dtype=np.float64)
    n_a, n_b = len(arr_a), len(arr_b)
    if n_a == 0 or n_b == 0:
        raise ValueError("Both groups must be non-empty.")

    obs_diff = float(arr_a.mean() - arr_b.mean())
    rng = np.random.default_rng(seed)

    # Non-parametric two-sample bootstrap for 95% CI of (mean_A - mean_B)
    idx_a = rng.integers(0, n_a, size=(n_resamples, n_a))
    idx_b = rng.integers(0, n_b, size=(n_resamples, n_b))
    boot_diffs = arr_a[idx_a].mean(axis=1) - arr_b[idx_b].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    # Exact-marginal two-sided Monte Carlo permutation test under H0: exchangeable strata
    pooled = np.concatenate([arr_a, arr_b])
    n_total = n_a + n_b
    extreme = 0
    abs_obs = abs(obs_diff)
    for _ in range(n_resamples):
        perm = rng.permutation(n_total)
        perm_diff = float(pooled[perm[:n_a]].mean() - pooled[perm[n_a:]].mean())
        if abs(perm_diff) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_resamples + 1)

    ci_a = bootstrap_ci(arr_a.tolist(), n_resamples=n_resamples, seed=seed)
    ci_b = bootstrap_ci(arr_b.tolist(), n_resamples=n_resamples, seed=seed + 1)

    return {
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": round(ci_a.mean, 6),
        "ci_a": [round(ci_a.ci_low, 6), round(ci_a.ci_high, 6)],
        "mean_b": round(ci_b.mean, 6),
        "ci_b": [round(ci_b.ci_low, 6), round(ci_b.ci_high, 6)],
        "diff_a_minus_b": round(obs_diff, 6),
        "diff_ci_95": [round(float(ci_low), 6), round(float(ci_high), 6)],
        "p_value_two_sided": round(float(p_val), 6),
    }


def _load_generation_by_qid(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Map qid -> script -> {citation_f1, faithfulness, e2e_correctness}."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for rec in load_jsonl(path):
        if rec.get("expected_unanswerable"):
            continue
        qid = str(rec["qid"])
        script = str(rec["script"])
        cm = rec["citation_metrics"]
        jd = rec["judge"]
        false_ref = bool(cm.get("false_refusal"))
        raw_corr = float(jd["answer_correctness"])
        e2e_corr = 1.0 if false_ref else raw_corr
        out.setdefault(qid, {})[script] = {
            "citation_f1": float(cm["citation_f1"]),
            "faithfulness": float(jd["faithfulness"]),
            "e2e_correctness": e2e_corr,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Qwen-drafter sensitivity on test.jsonl.")
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/test.jsonl"))
    parser.add_argument("--retrieval-dir", type=Path, default=Path("results/retrieval"))
    parser.add_argument("--generation-dir", type=Path, default=Path("results/generation"))
    parser.add_argument("--out", type=Path, default=Path("results/drafter_bias_audit_test.json"))
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    eval_items = load_jsonl(args.eval_file)
    ans_items = [
        it
        for it in eval_items
        if it.get("question_type") != "unanswerable" and it.get("evidence_mode") != "none"
    ]

    strata_counts = Counter(it.get("draft_model") or "human_authored" for it in ans_items)
    qtype_by_stratum = Counter(
        (it.get("draft_model") or "human_authored", it["question_type"]) for it in ans_items
    )

    qwen_qids = [it["qid"] for it in ans_items if it.get("draft_model") == "groq/qwen/qwen3.8-27b"]
    non_qwen_qids = [
        it["qid"] for it in ans_items if it.get("draft_model") != "groq/qwen/qwen3.8-27b"
    ]
    non_qwen_single_qids = [
        it["qid"]
        for it in ans_items
        if it.get("draft_model") != "groq/qwen/qwen3.8-27b"
        and it.get("question_type") != "multi_clause"
    ]
    gpt_oss_qids = [
        it["qid"] for it in ans_items if it.get("draft_model") == "groq/openai/gpt-oss-120b"
    ]
    human_qids = [it["qid"] for it in ans_items if not it.get("draft_model")]

    # Load retrieval per-query metrics
    bm25_raw = json.loads((args.retrieval_dir / "bm25_test.json").read_text(encoding="utf-8"))
    bm25_norm = json.loads(
        (args.retrieval_dir / "bm25_norm_romanized_test.json").read_text(encoding="utf-8")
    )
    rerank_raw = json.loads(
        (args.retrieval_dir / "rerank_bge-reranker-v2-m3_test.json").read_text(encoding="utf-8")
    )
    rerank_norm = json.loads(
        (args.retrieval_dir / "norm_romanized_bge-m3_rerank_test.json").read_text(encoding="utf-8")
    )

    pq_bm25_dev = bm25_raw["scripts"]["devanagari"]["metrics"]["per_query"]
    pq_bm25_rom = bm25_raw["scripts"]["romanized"]["metrics"]["per_query"]
    pq_bm25_norm = bm25_norm["metrics"]["per_query"]

    pq_rr_dev = rerank_raw["scripts"]["devanagari"]["metrics"]["per_query"]
    pq_rr_rom = rerank_raw["scripts"]["romanized"]["metrics"]["per_query"]
    pq_rr_norm = rerank_norm["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"]

    def _vec(pq: Any, qids: list[str], metric: str = "ndcg@10") -> list[float]:
        _, v = extract_per_query_vector(pq, metric, qids=qids)
        return [float(x) for x in v]

    def _diff_vec(
        pq_1: Any, pq_2: Any, qids: list[str], metric: str = "ndcg@10"
    ) -> list[float]:
        _, v1 = extract_per_query_vector(pq_1, metric, qids=qids)
        _, v2 = extract_per_query_vector(pq_2, metric, qids=qids)
        return [float(a) - float(b) for a, b in zip(v1, v2, strict=True)]

    retrieval_tests = {
        "bm25_norm_minus_dev_ndcg10__qwen_vs_non_qwen": two_sample_diff_test(
            _diff_vec(pq_bm25_norm, pq_bm25_dev, qwen_qids),
            _diff_vec(pq_bm25_norm, pq_bm25_dev, non_qwen_qids),
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "rerank_norm_minus_dev_ndcg10__qwen_vs_non_qwen": two_sample_diff_test(
            _diff_vec(pq_rr_norm, pq_rr_dev, qwen_qids),
            _diff_vec(pq_rr_norm, pq_rr_dev, non_qwen_qids),
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "rerank_norm_minus_dev_ndcg10__qwen_vs_non_qwen_single_clause": two_sample_diff_test(
            _diff_vec(pq_rr_norm, pq_rr_dev, qwen_qids),
            _diff_vec(pq_rr_norm, pq_rr_dev, non_qwen_single_qids),
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "rerank_norm_minus_dev_ndcg10__qwen_vs_gpt_oss_120b": two_sample_diff_test(
            _diff_vec(pq_rr_norm, pq_rr_dev, qwen_qids),
            _diff_vec(pq_rr_norm, pq_rr_dev, gpt_oss_qids),
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
        "rerank_norm_minus_raw_rom_ndcg10__qwen_vs_non_qwen": two_sample_diff_test(
            _diff_vec(pq_rr_norm, pq_rr_rom, qwen_qids),
            _diff_vec(pq_rr_norm, pq_rr_rom, non_qwen_qids),
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
    }

    # Per-stratum absolute retrieval summary
    retrieval_by_stratum: dict[str, Any] = {}
    for name, qids in [
        ("all_answerable", [it["qid"] for it in ans_items]),
        ("non_qwen_drafted", non_qwen_qids),
        ("non_qwen_single_clause", non_qwen_single_qids),
        ("human_authored", human_qids),
        ("gpt_oss_120b_drafted", gpt_oss_qids),
        ("qwen3_8_27b_drafted", qwen_qids),
    ]:
        c_dev = bootstrap_ci(_vec(pq_rr_dev, qids), n_resamples=args.n_resamples, seed=args.seed)
        c_norm = bootstrap_ci(_vec(pq_rr_norm, qids), n_resamples=args.n_resamples, seed=args.seed)
        c_bm25_n = bootstrap_ci(
            _vec(pq_bm25_norm, qids), n_resamples=args.n_resamples, seed=args.seed
        )
        c_gap = bootstrap_ci(
            _diff_vec(pq_rr_norm, pq_rr_dev, qids), n_resamples=args.n_resamples, seed=args.seed
        )
        retrieval_by_stratum[name] = {
            "n_items": len(qids),
            "dev_hybrid_rerank_ndcg10": round(c_dev.mean, 4),
            "norm_rom_bm25_ndcg10": round(c_bm25_n.mean, 4),
            "norm_rom_hybrid_rerank_ndcg10": round(c_norm.mean, 4),
            "paired_gap_norm_minus_dev": round(c_gap.mean, 4),
            "paired_gap_ci_95": [round(c_gap.ci_low, 4), round(c_gap.ci_high, 4)],
        }

    # Load generation results
    gem_gen = _load_generation_by_qid(
        args.generation_dir / "best_script_aware__gemini__gemini-3.5-flash-lite_test_judged.jsonl"
    )
    qwen_gen = _load_generation_by_qid(
        args.generation_dir / "best_script_aware__groq__qwen_qwen3.8-27b_test_judged.jsonl"
    )

    def _item_avg(
        store: dict[str, dict[str, dict[str, float]]],
        qids: list[str],
        metric: str,
        scripts: tuple[str, ...] = ("devanagari", "romanized", "english"),
    ) -> list[float]:
        return [
            float(np.mean([store[q][s][metric] for s in scripts]))
            for q in qids
        ]

    def _item_paired_delta(
        qids: list[str],
        metric: str,
        scripts: tuple[str, ...] = ("devanagari", "romanized", "english"),
    ) -> list[float]:
        return [
            float(np.mean([qwen_gen[q][s][metric] - gem_gen[q][s][metric] for s in scripts]))
            for q in qids
        ]

    generation_tests: dict[str, Any] = {}
    for metric in ("citation_f1", "e2e_correctness", "faithfulness"):
        generation_tests[f"{metric}__qwen_minus_gemini__qwen_vs_non_qwen"] = two_sample_diff_test(
            _item_paired_delta(qwen_qids, metric),
            _item_paired_delta(non_qwen_qids, metric),
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        generation_tests[f"{metric}__qwen_minus_gemini__qwen_vs_gpt_oss_120b"] = (
            two_sample_diff_test(
                _item_paired_delta(qwen_qids, metric),
                _item_paired_delta(gpt_oss_qids, metric),
                n_resamples=args.n_resamples,
                seed=args.seed,
            )
        )

    # Romanized-only generation self-preference check (combines Qwen normalizer + Qwen generator)
    for metric in ("citation_f1", "e2e_correctness"):
        generation_tests[f"romanized_only_{metric}__qwen_minus_gemini__qwen_vs_non_qwen"] = (
            two_sample_diff_test(
                _item_paired_delta(qwen_qids, metric, scripts=("romanized",)),
                _item_paired_delta(non_qwen_qids, metric, scripts=("romanized",)),
                n_resamples=args.n_resamples,
                seed=args.seed,
            )
        )

    generation_by_stratum: dict[str, Any] = {}
    for name, qids in [
        ("all_answerable", [it["qid"] for it in ans_items]),
        ("non_qwen_drafted", non_qwen_qids),
        ("non_qwen_single_clause", non_qwen_single_qids),
        ("human_authored", human_qids),
        ("gpt_oss_120b_drafted", gpt_oss_qids),
        ("qwen3_8_27b_drafted", qwen_qids),
    ]:
        generation_by_stratum[name] = {
            "n_items": len(qids),
            "n_query_script_pairs": len(qids) * 3,
            "gemini_citation_f1": round(float(np.mean(_item_avg(gem_gen, qids, "citation_f1"))), 4),
            "qwen_citation_f1": round(float(np.mean(_item_avg(qwen_gen, qids, "citation_f1"))), 4),
            "delta_qwen_minus_gemini_cit_f1": round(
                float(np.mean(_item_paired_delta(qids, "citation_f1"))), 4
            ),
            "gemini_e2e_correctness": round(
                float(np.mean(_item_avg(gem_gen, qids, "e2e_correctness"))), 4
            ),
            "qwen_e2e_correctness": round(
                float(np.mean(_item_avg(qwen_gen, qids, "e2e_correctness"))), 4
            ),
            "delta_qwen_minus_gemini_e2e_corr": round(
                float(np.mean(_item_paired_delta(qids, "e2e_correctness"))), 4
            ),
        }

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "qwen_drafter_circularity_and_self_preference_audit",
        "eval_file": str(args.eval_file),
        "n_answerable_items": len(ans_items),
        "strata_item_counts": dict(strata_counts),
        "question_type_by_stratum": {f"{k[0]}::{k[1]}": v for k, v in sorted(qtype_by_stratum.items())},
        "retrieval_by_stratum": retrieval_by_stratum,
        "retrieval_diff_in_diffs_tests": retrieval_tests,
        "generation_by_stratum": generation_by_stratum,
        "generation_diff_in_diffs_tests": generation_tests,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 1. Retrieval Normalization (qwen3.8-27b) by Drafter Stratum ===\n")
    ret_rows = [
        [
            k,
            v["n_items"],
            f"{v['dev_hybrid_rerank_ndcg10']:.4f}",
            f"{v['norm_rom_bm25_ndcg10']:.4f}",
            f"{v['norm_rom_hybrid_rerank_ndcg10']:.4f}",
            f"{v['paired_gap_norm_minus_dev']:+.4f} [{v['paired_gap_ci_95'][0]:+.3f}, {v['paired_gap_ci_95'][1]:+.3f}]",
        ]
        for k, v in retrieval_by_stratum.items()
    ]
    print(
        tabulate(
            ret_rows,
            headers=["Stratum", "N", "Dev Rerank nDCG", "Norm BM25 nDCG", "Norm Rerank nDCG", "Gap (Norm - Dev) [95% CI]"],
            tablefmt="github",
        )
    )

    print("\n=== 2. Generation (Qwen 3.8 27B vs. Gemini 3.5 Flash Lite) by Drafter Stratum ===\n")
    gen_rows = [
        [
            k,
            v["n_items"],
            f"{v['gemini_citation_f1']:.4f}",
            f"{v['qwen_citation_f1']:.4f}",
            f"{v['delta_qwen_minus_gemini_cit_f1']:+.4f}",
            f"{v['gemini_e2e_correctness']:.3f}",
            f"{v['qwen_e2e_correctness']:.3f}",
            f"{v['delta_qwen_minus_gemini_e2e_corr']:+.3f}",
        ]
        for k, v in generation_by_stratum.items()
    ]
    print(
        tabulate(
            gen_rows,
            headers=["Stratum", "N", "Gem CitF1", "Qwen CitF1", "Δ CitF1", "Gem E2E", "Qwen E2E", "Δ E2E"],
            tablefmt="github",
        )
    )

    print("\n=== 3. Difference-in-Differences Hypothesis Tests (Qwen-Drafted vs. Non-Qwen-Drafted) ===\n")
    did_rows = []
    for label, res in [
        ("Retrieval: (Norm - Dev) nDCG@10 [BM25]", retrieval_tests["bm25_norm_minus_dev_ndcg10__qwen_vs_non_qwen"]),
        ("Retrieval: (Norm - Dev) nDCG@10 [Hybrid+Rerank]", retrieval_tests["rerank_norm_minus_dev_ndcg10__qwen_vs_non_qwen"]),
        ("Retrieval: (Norm - Dev) nDCG@10 [Single-Clause Only]", retrieval_tests["rerank_norm_minus_dev_ndcg10__qwen_vs_non_qwen_single_clause"]),
        ("Retrieval: (Norm - Dev) nDCG@10 [Qwen vs. GPT-OSS-120B]", retrieval_tests["rerank_norm_minus_dev_ndcg10__qwen_vs_gpt_oss_120b"]),
        ("Generation: (Qwen - Gemini) Citation F1 [All 3 Scripts]", generation_tests["citation_f1__qwen_minus_gemini__qwen_vs_non_qwen"]),
        ("Generation: (Qwen - Gemini) E2E Correctness [All 3 Scripts]", generation_tests["e2e_correctness__qwen_minus_gemini__qwen_vs_non_qwen"]),
        ("Generation: (Qwen - Gemini) Faithfulness [All 3 Scripts]", generation_tests["faithfulness__qwen_minus_gemini__qwen_vs_non_qwen"]),
        ("Generation: (Qwen - Gemini) Citation F1 [Romanized Only]", generation_tests["romanized_only_citation_f1__qwen_minus_gemini__qwen_vs_non_qwen"]),
    ]:
        did_rows.append(
            [
                label,
                f"{res['mean_a']:+.4f} (n={res['n_a']})",
                f"{res['mean_b']:+.4f} (n={res['n_b']})",
                f"{res['diff_a_minus_b']:+.4f} [{res['diff_ci_95'][0]:+.4f}, {res['diff_ci_95'][1]:+.4f}]",
                f"p={res['p_value_two_sided']:.4f}",
            ]
        )
    print(
        tabulate(
            did_rows,
            headers=["Test", "Qwen-Drafted", "Control", "DiD (QwenDraft - Control)", "p-value"],
            tablefmt="github",
        )
    )
    print(f"\nSaved drafter bias audit to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
