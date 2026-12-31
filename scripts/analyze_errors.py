#!/usr/bin/env python3
"""Error analysis audit script for retrieval and grounded RAG logs.

Programmatically audits all retrieval and generation logs to extract 100%
verified counts and concrete examples for ``results/error_analysis.md``:

  1. Mystery #1: ``multi_clause`` 27.5% false-refusal rate despite 96.1%
     Context Gold Hit across BOTH Gemini 3.5 Flash Lite and Qwen 3.8 27B
     (checks AllGold@5 vs Hit@5!).
  2. Mystery #2: ``-0.116`` nDCG@10 residual gap between normalized Romanized
     (0.791) and native Devanagari (0.907) on ``bge-reranker-v2-m3``.
  3. Mystery #3: Naive RRF collapse on English (66.3% -> 27.4% R@5) caused by
     stray ASCII tokens in Nepali chunks.
  4. Stratified 50-case failure audit across Devanagari, Romanized, and English
     covering both Gemini 3.5 Flash Lite and Qwen 3.8 27B (plus cross-family
     judge scores).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.generation_metrics import _summarize_subset
from src.evaluation.retrieval_metrics import all_gold_at_k, hit_at_k, ndcg_at_k, recall_at_k
from src.retrieval.bm25 import tokenize

ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def audit_mystery_1_multi_clause(
    eval_by_qid: dict[str, dict[str, Any]],
    gen_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Decompose multi_clause false refusals by AllGold@5 vs partial gold in Top-5."""
    out: dict[str, Any] = {}
    for run_label, rows in gen_runs.items():
        mc_rows = [r for r in rows if r.get("question_type") == "multi_clause"]
        total = len(mc_rows)
        hit_any = 0
        all_gold = 0
        refused_total = 0
        refused_when_all_gold = 0
        refused_when_partial_gold = 0
        refused_when_no_gold = 0
        answered_when_partial_gold = 0
        by_script: dict[str, Counter] = defaultdict(Counter)
        examples: list[dict[str, Any]] = []

        for r in mc_rows:
            qid = r["qid"]
            gen = r.get("generation") or {}
            item = eval_by_qid[qid]
            gold_ids = set(item["gold_chunk_ids"])
            acc_ids = set(item.get("acceptable_chunk_ids", []))
            ctx_ids = list(gen.get("retrieved_chunk_ids", []))[:5]
            ctx_set = set(ctx_ids)

            has_any = bool(ctx_set & (gold_ids | acc_ids))
            has_all = gold_ids.issubset(ctx_set)
            refused = bool(gen.get("is_refusal"))
            script = r.get("script", "unknown")

            if has_any:
                hit_any += 1
            if has_all:
                all_gold += 1
            by_script[script]["total"] += 1
            by_script[script]["all_gold"] += int(has_all)
            by_script[script]["partial_gold"] += int(has_any and not has_all)
            by_script[script]["no_gold"] += int(not has_any)
            by_script[script]["refused"] += int(refused)

            if refused:
                refused_total += 1
                if has_all:
                    refused_when_all_gold += 1
                    cat = "refused_despite_all_gold"
                elif has_any:
                    refused_when_partial_gold += 1
                    cat = "refused_due_to_partial_gold"
                else:
                    refused_when_no_gold += 1
                    cat = "refused_due_to_no_gold"
                examples.append(
                    {
                        "qid": qid,
                        "script": script,
                        "category": cat,
                        "gold_chunk_ids": sorted(gold_ids),
                        "retrieved_top5": ctx_ids,
                        "missing_gold_ids": sorted(gold_ids - ctx_set),
                        "query": gen.get("query", "")[:200],
                        "answer": (gen.get("answer") or "")[:240],
                    }
                )
            else:
                if has_any and not has_all:
                    answered_when_partial_gold += 1

        out[run_label] = {
            "total_multi_clause_queries": total,
            "context_hit_any_gold": hit_any,
            "context_hit_any_rate": round(hit_any / total, 4) if total else 0.0,
            "context_all_gold": all_gold,
            "context_all_gold_rate": round(all_gold / total, 4) if total else 0.0,
            "partial_gold_only_count": hit_any - all_gold,
            "no_gold_count": total - hit_any,
            "refused_total": refused_total,
            "false_refusal_rate": round(refused_total / total, 4) if total else 0.0,
            "refused_when_all_gold": refused_when_all_gold,
            "refused_when_partial_gold": refused_when_partial_gold,
            "refused_when_no_gold": refused_when_no_gold,
            "answered_when_partial_gold": answered_when_partial_gold,
            "by_script": {k: dict(v) for k, v in by_script.items()},
            "refusal_examples": examples,
        }

    # Check overlap between Gemini and Qwen refusals
    gem_ref = {(e["qid"], e["script"]) for e in out["gemini"]["refusal_examples"]}
    qwen_ref = {(e["qid"], e["script"]) for e in out["qwen"]["refusal_examples"]}
    out["overlap_gemini_vs_qwen"] = {
        "gemini_refused": len(gem_ref),
        "qwen_refused": len(qwen_ref),
        "both_refused": len(gem_ref & qwen_ref),
        "gemini_only": sorted(list(gem_ref - qwen_ref)),
        "qwen_only": sorted(list(qwen_ref - gem_ref)),
    }
    return out


def audit_mystery_2_romanized_gap(
    eval_items: list[dict[str, Any]],
    rerank_test: dict[str, Any],
    norm_rerank_test: dict[str, Any],
    norm_queries: dict[str, Any],
) -> dict[str, Any]:
    """Decompose the -0.116 nDCG@10 gap between normalized Romanized and native Devanagari."""
    dev_preds = rerank_test["scripts"]["devanagari"]["predictions"]
    norm_preds = norm_rerank_test["stages"]["hybrid_rrf_rerank"]["predictions"]
    norm_hybrid_preds = norm_rerank_test["stages"]["hybrid_rrf"]["predictions"]
    dev_hybrid_path = ROOT / "results/retrieval/hybrid_rrf_script_aware_bge-m3_test.json"
    dev_hybrid_preds = json.loads(dev_hybrid_path.read_text(encoding="utf-8"))["scripts"]["devanagari"]["predictions"]

    gaps: list[dict[str, Any]] = []
    dev_ndcgs: list[float] = []
    norm_ndcgs: list[float] = []

    norm_better = 0
    tied = 0
    dev_better = 0
    miss_at_stage1_top25 = 0
    hit_stage1_but_rerank_dropped = 0
    both_missed = 0

    for item in eval_items:
        if item.get("question_type") == "unanswerable" or item.get("evidence_mode") == "none":
            continue
        qid = item["qid"]
        gold = item["gold_chunk_ids"]
        acc = item.get("acceptable_chunk_ids", [])

        d_ids = [p["chunk_id"] for p in dev_preds[qid]]
        n_ids = [p["chunk_id"] for p in norm_preds[qid]]
        d_hyb_ids = [p["chunk_id"] for p in dev_hybrid_preds[qid][:25]]
        n_hyb_ids = [p["chunk_id"] for p in norm_hybrid_preds[qid][:25]]

        d_ndcg = ndcg_at_k(d_ids, gold, 10, acceptable_ids=acc)
        n_ndcg = ndcg_at_k(n_ids, gold, 10, acceptable_ids=acc)
        dev_ndcgs.append(d_ndcg)
        norm_ndcgs.append(n_ndcg)

        delta = n_ndcg - d_ndcg
        if abs(delta) < 1e-9:
            tied += 1
            if d_ndcg == 0.0:
                both_missed += 1
        elif delta > 0:
            norm_better += 1
        else:
            dev_better += 1
            d_in25 = hit_at_k(d_hyb_ids, gold, 25, acceptable_ids=acc) > 0
            n_in25 = hit_at_k(n_hyb_ids, gold, 25, acceptable_ids=acc) > 0
            if d_in25 and not n_in25:
                stage_cause = "stage1_candidate_miss_top25"
                miss_at_stage1_top25 += 1
            elif d_in25 and n_in25:
                stage_cause = "reranker_rank_drop"
                hit_stage1_but_rerank_dropped += 1
            else:
                stage_cause = "other"

            nq = norm_queries[qid]
            gaps.append(
                {
                    "qid": qid,
                    "question_type": item.get("question_type"),
                    "source_authority": item.get("source_authority"),
                    "dev_ndcg": round(d_ndcg, 4),
                    "norm_ndcg": round(n_ndcg, 4),
                    "delta": round(delta, 4),
                    "stage_cause": stage_cause,
                    "dev_in_top25": d_in25,
                    "norm_in_top25": n_in25,
                    "gold_chunk_ids": gold,
                    "dev_top1": d_ids[0] if d_ids else "",
                    "norm_top1": n_ids[0] if n_ids else "",
                    "query_romanized": item["query_romanized"],
                    "normalized_devanagari": nq.get("normalized_devanagari", ""),
                    "gold_devanagari": item["query_devanagari"],
                }
            )

    gaps.sort(key=lambda x: x["delta"])
    mean_dev = sum(dev_ndcgs) / len(dev_ndcgs)
    mean_norm = sum(norm_ndcgs) / len(norm_ndcgs)
    total_neg_delta = sum(g["delta"] for g in gaps)
    stage1_neg_delta = sum(g["delta"] for g in gaps if g["stage_cause"] == "stage1_candidate_miss_top25")
    rerank_neg_delta = sum(g["delta"] for g in gaps if g["stage_cause"] == "reranker_rank_drop")

    return {
        "n_answerable": len(dev_ndcgs),
        "mean_devanagari_ndcg10": round(mean_dev, 6),
        "mean_norm_romanized_ndcg10": round(mean_norm, 6),
        "net_gap": round(mean_norm - mean_dev, 6),
        "counts": {
            "dev_better_than_norm": dev_better,
            "tied": tied,
            "both_zero": both_missed,
            "norm_better_than_dev": norm_better,
            "stage1_candidate_miss_top25": miss_at_stage1_top25,
            "reranker_rank_drop": hit_stage1_but_rerank_dropped,
        },
        "gap_contribution": {
            "total_negative_delta_sum": round(total_neg_delta, 4),
            "from_stage1_top25_miss_sum": round(stage1_neg_delta, 4),
            "from_reranker_rank_drop_sum": round(rerank_neg_delta, 4),
            "stage1_share_of_losses": round(stage1_neg_delta / total_neg_delta, 4) if total_neg_delta else 0.0,
            "reranker_share_of_losses": round(rerank_neg_delta / total_neg_delta, 4) if total_neg_delta else 0.0,
        },
        "by_question_type_losses": dict(Counter(g["question_type"] for g in gaps)),
        "by_source_losses": dict(Counter(g["source_authority"] for g in gaps)),
        "worst_20_cases": gaps[:20],
        "all_losses": gaps,
    }


def audit_mystery_3_naive_rrf_collapse(
    eval_items: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    naive_rrf_test: dict[str, Any],
    script_aware_rrf_test: dict[str, Any],
    bm25_test: dict[str, Any],
    dense_test: dict[str, Any],
) -> dict[str, Any]:
    """Quantify and pull concrete examples of English Naive RRF collapse (66.3% -> 27.4% R@5)."""
    naive_en = naive_rrf_test["scripts"]["english"]["predictions"]
    sa_en = script_aware_rrf_test["scripts"]["english"]["predictions"]
    bm25_en = bm25_test["scripts"]["english"]["predictions"]
    dense_en = dense_test["scripts"]["english"]["predictions"]

    collapsed: list[dict[str, Any]] = []
    token_counter: Counter = Counter()
    r5_naive_list: list[float] = []
    r5_sa_list: list[float] = []

    for item in eval_items:
        if item.get("question_type") == "unanswerable" or item.get("evidence_mode") == "none":
            continue
        qid = item["qid"]
        gold = item["gold_chunk_ids"]
        acc = item.get("acceptable_chunk_ids", [])
        emode = item.get("evidence_mode", "single")

        n_ids = [p["chunk_id"] for p in naive_en[qid]]
        s_ids = [p["chunk_id"] for p in sa_en[qid]]
        r5_n = recall_at_k(n_ids, gold, 5, acceptable_ids=acc, evidence_mode=emode)
        r5_s = recall_at_k(s_ids, gold, 5, acceptable_ids=acc, evidence_mode=emode)
        r5_naive_list.append(r5_n)
        r5_sa_list.append(r5_s)

        if r5_s > r5_n:
            q_ascii = set(ASCII_TOKEN_RE.findall(item["query_english"].lower()))
            b_top3 = bm25_en[qid][:3]
            nonzero_bm25 = [b for b in b_top3 if b["score"] > 0]
            matched_tokens_all: list[str] = []
            for b in nonzero_bm25:
                c_toks = set(tokenize(chunks_by_id[b["chunk_id"]]["text"]))
                overlap = sorted(q_ascii & c_toks)
                for tok in overlap:
                    token_counter[tok] += 1
                matched_tokens_all.extend(overlap)

            collapsed.append(
                {
                    "qid": qid,
                    "query_english": item["query_english"],
                    "gold_chunk_ids": gold,
                    "r5_script_aware": r5_s,
                    "r5_naive_rrf": r5_n,
                    "dense_top1": dense_en[qid][0]["chunk_id"],
                    "naive_top3": [
                        {
                            "chunk_id": p["chunk_id"],
                            "bm25_rank": p.get("bm25_rank"),
                            "bm25_score": p.get("bm25_score"),
                            "dense_rank": p.get("dense_rank"),
                            "rrf_score": p.get("score"),
                        }
                        for p in naive_en[qid][:3]
                    ],
                    "matched_stray_ascii_tokens": sorted(set(matched_tokens_all)),
                }
            )

    return {
        "n_answerable": len(r5_naive_list),
        "script_aware_r5": round(sum(r5_sa_list) / len(r5_sa_list), 4),
        "naive_rrf_r5": round(sum(r5_naive_list) / len(r5_naive_list), 4),
        "r5_drop": round((sum(r5_naive_list) - sum(r5_sa_list)) / len(r5_naive_list), 4),
        "num_collapsed_queries": len(collapsed),
        "top_culprit_ascii_tokens": token_counter.most_common(25),
        "examples": collapsed[:15],
    }


def audit_generation_failures(
    eval_by_qid: dict[str, dict[str, Any]],
    judged_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Build complete failure taxonomy across all 690 queries for Gemini and Qwen."""
    out: dict[str, Any] = {}
    for run_label, rows in judged_runs.items():
        ans_rows = [r for r in rows if not r.get("expected_unanswerable")]
        unans_rows = [r for r in rows if r.get("expected_unanswerable")]

        taxonomy = Counter()
        by_script_tax: dict[str, Counter] = defaultdict(Counter)
        failure_cases: list[dict[str, Any]] = []

        for r in ans_rows:
            qid = r["qid"]
            script = r["script"]
            gen = r.get("generation") or {}
            item = eval_by_qid[qid]
            gold_ids = set(item["gold_chunk_ids"])
            acc_ids = set(item.get("acceptable_chunk_ids", []))
            ctx_set = set(gen.get("retrieved_chunk_ids", [])[:5])

            has_any = bool(ctx_set & (gold_ids | acc_ids))
            has_all = gold_ids.issubset(ctx_set)
            refused = bool(gen.get("is_refusal"))
            halluc_cits = gen.get("hallucinated_citations") or []
            ver_cits = set(gen.get("verified_citations") or [])
            judge = r.get("judge") or {}
            faith = judge.get("faithfulness")
            corr = judge.get("answer_correctness")

            # Mutually exclusive primary failure category
            if not has_any:
                cat = "retrieval_miss_no_gold_in_top5"
            elif refused and not has_all:
                cat = "partial_evidence_false_refusal_multi_clause"
            elif refused and has_all:
                cat = "false_refusal_despite_full_gold"
            elif halluc_cits:
                cat = "hallucinated_citation"
            elif not (ver_cits & (gold_ids | acc_ids)):
                cat = "wrong_citation_despite_gold_in_context"
            elif corr is not None and corr <= 2:
                cat = "wrong_or_incomplete_answer_low_correctness"
            elif faith is not None and faith <= 2:
                cat = "unfaithful_answer_low_faithfulness"
            else:
                cat = "success"

            taxonomy[cat] += 1
            by_script_tax[script][cat] += 1

            if cat != "success":
                failure_cases.append(
                    {
                        "qid": qid,
                        "script": script,
                        "question_type": r.get("question_type"),
                        "category": cat,
                        "has_any_gold": has_any,
                        "has_all_gold": has_all,
                        "refused": refused,
                        "verified_citations": sorted(ver_cits),
                        "hallucinated_citations": halluc_cits,
                        "gold_chunk_ids": sorted(gold_ids),
                        "judge_faithfulness": faith,
                        "judge_correctness": corr,
                        "judge_correctness_reason": (judge.get("correctness_reason") or "")[:200],
                        "judge_faithfulness_reason": (judge.get("faithfulness_reason") or "")[:200],
                        "query": (gen.get("query") or "")[:180],
                        "answer": (gen.get("answer") or "")[:220],
                    }
                )

        unans_failures = [r for r in unans_rows if not (r.get("generation") or {}).get("is_refusal")]
        out[run_label] = {
            "n_answerable": len(ans_rows),
            "n_unanswerable": len(unans_rows),
            "unanswerable_hallucinations": len(unans_failures),
            "taxonomy": dict(taxonomy),
            "by_script": {k: dict(v) for k, v in by_script_tax.items()},
            "total_answerable_failures": len(failure_cases),
            "failure_cases": failure_cases,
        }
    return out


def audit_structural_schedules_and_amendments(
    eval_items: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    rerank_test: dict[str, Any],
    norm_rerank_test: dict[str, Any],
    judged_runs: dict[str, list[dict[str, Any]]],
    gen_tax: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Audit retrieval and RAG errors across statutory schedules/tables and amendments/reviews."""
    ans_items = [
        it
        for it in eval_items
        if it.get("question_type") != "unanswerable" and it.get("evidence_mode") != "none"
    ]

    sched_qids = {
        it["qid"]
        for it in ans_items
        if any("अनुसूची" in (chunks_by_id[cid].get("section") or "") for cid in it["gold_chunk_ids"])
    }
    non_sched_qids = {it["qid"] for it in ans_items if it["qid"] not in sched_qids}
    inline_amend_qids = {
        it["qid"]
        for it in ans_items
        if any("संशोध" in chunks_by_id[cid]["text"] for cid in it["gold_chunk_ids"])
    }
    unamend_qids = {it["qid"] for it in ans_items if it["qid"] not in inline_amend_qids}
    mp_series_qids = {
        it["qid"]
        for it in ans_items
        if any(cid.startswith("nrb_mp_") for cid in it["gold_chunk_ids"])
    }
    mp_review_qids = {
        it["qid"]
        for it in ans_items
        if any(any(tag in cid for tag in ("_midterm_", "_q1_", "_annual_")) for cid in it["gold_chunk_ids"])
    }
    non_mp_qids = {it["qid"] for it in ans_items if it["qid"] not in mp_series_qids}
    multi_clause_qids = {
        it["qid"] for it in ans_items if it.get("question_type") == "multi_clause"
    }

    dev_pq = rerank_test["scripts"]["devanagari"]["metrics"]["per_query"]
    rom_pq = norm_rerank_test["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"]
    en_pq = rerank_test["scripts"]["english"]["metrics"]["per_query"]

    strata_defs = [
        ("schedule_section", sched_qids),
        ("body_clause_non_schedule", non_sched_qids),
        ("inline_amended_clauses", inline_amend_qids),
        ("unamended_clauses", unamend_qids),
        ("mp_series_baseline_and_reviews", mp_series_qids),
        ("mp_temporal_reviews_only", mp_review_qids),
        ("non_mp_statutes", non_mp_qids),
        ("multi_clause_synthesis", multi_clause_qids),
    ]

    strata_out: dict[str, Any] = {}
    for key, qset in strata_defs:
        qlist = sorted(qset)
        n_q = len(qlist)
        dev_ndcg = sum(dev_pq[q]["metrics"]["ndcg@10"] for q in qlist) / n_q
        rom_ndcg = sum(rom_pq[q]["metrics"]["ndcg@10"] for q in qlist) / n_q
        en_ndcg = sum(en_pq[q]["metrics"]["ndcg@10"] for q in qlist) / n_q

        rag_by_model: dict[str, Any] = {}
        for m_key, rows in judged_runs.items():
            sub_rows = [r for r in rows if r["qid"] in qset and not r.get("expected_unanswerable")]
            s = _summarize_subset(sub_rows)
            rag_by_model[m_key] = {
                "n_runs": len(sub_rows),
                "gold_hit_at_5": round(float(s["context_gold_hit_rate"]), 4),
                "citation_f1": round(float(s["citation_f1"]), 4),
                "false_refusal_rate": round(float(s["false_refusal_rate"]), 4),
                "hallucinated_citation_rate": round(float(s["hallucinated_citation_rate"]), 4),
                "e2e_correct_rate_ge4": round(float(s["e2e_correct_rate_ge4"]), 4),
            }

        strata_out[key] = {
            "n_items": n_q,
            "item_share": round(n_q / len(ans_items), 4),
            "retrieval_ndcg10": {
                "devanagari_rerank": round(dev_ndcg, 4),
                "norm_romanized_rerank": round(rom_ndcg, 4),
                "english_rerank": round(en_ndcg, 4),
            },
            "rag": rag_by_model,
        }

    gem_misses = [
        c
        for c in gen_tax["gemini"]["failure_cases"]
        if c["category"] == "retrieval_miss_no_gold_in_top5"
    ]
    sched_misses = sum(1 for c in gem_misses if c["qid"] in sched_qids)

    halluc_mp_counts: dict[str, Any] = {}
    for m_key, rows in judged_runs.items():
        halluc_rows = [
            r for r in rows if (r.get("generation") or {}).get("hallucinated_citations")
        ]
        mp_halluc = sum(1 for r in halluc_rows if r["qid"] in mp_series_qids)
        halluc_mp_counts[m_key] = {
            "total_hallucinated_runs": len(halluc_rows),
            "mp_series_hallucinated_runs": mp_halluc,
        }

    return {
        "strata": strata_out,
        "schedule_share_of_top5_misses": {
            "schedule_misses": sched_misses,
            "total_top5_misses": len(gem_misses),
            "share": round(sched_misses / max(1, len(gem_misses)), 4),
        },
        "mp_version_splicing_in_hallucinated_citations": halluc_mp_counts,
    }


def main() -> int:
    eval_items = load_jsonl(ROOT / "data/eval/test.jsonl")
    eval_by_qid = {it["qid"]: it for it in eval_items}
    chunks = load_jsonl(ROOT / "data/processed/chunks.jsonl")
    chunks_by_id = {c["chunk_id"]: c for c in chunks}

    gem_judged = load_jsonl(
        ROOT / "results/generation/best_script_aware__gemini__gemini-3.5-flash-lite_test_judged.jsonl"
    )
    qwen_judged = load_jsonl(
        ROOT / "results/generation/best_script_aware__groq__qwen_qwen3.8-27b_test_judged.jsonl"
    )
    gen_runs = {"gemini": gem_judged, "qwen": qwen_judged}

    rerank_test = json.loads(
        (ROOT / "results/retrieval/rerank_bge-reranker-v2-m3_test.json").read_text(encoding="utf-8")
    )
    norm_rerank_test = json.loads(
        (ROOT / "results/retrieval/norm_romanized_bge-m3_rerank_test.json").read_text(encoding="utf-8")
    )
    norm_queries = json.loads(
        (ROOT / "results/retrieval/normalized_queries_qwen_qwen3.8-27b_test.json").read_text(encoding="utf-8")
    )["queries"]
    naive_rrf_test = json.loads(
        (ROOT / "results/retrieval/hybrid_rrf_bge-m3_test.json").read_text(encoding="utf-8")
    )
    sa_rrf_test = json.loads(
        (ROOT / "results/retrieval/hybrid_rrf_script_aware_bge-m3_test.json").read_text(encoding="utf-8")
    )
    bm25_test = json.loads(
        (ROOT / "results/retrieval/bm25_test.json").read_text(encoding="utf-8")
    )
    dense_test = json.loads(
        (ROOT / "results/retrieval/dense_bge-m3_test.json").read_text(encoding="utf-8")
    )

    m1 = audit_mystery_1_multi_clause(eval_by_qid, gen_runs)
    m2 = audit_mystery_2_romanized_gap(eval_items, rerank_test, norm_rerank_test, norm_queries)
    m3 = audit_mystery_3_naive_rrf_collapse(
        eval_items, chunks_by_id, naive_rrf_test, sa_rrf_test, bm25_test, dense_test
    )
    gen_tax = audit_generation_failures(eval_by_qid, gen_runs)
    struct_audit = audit_structural_schedules_and_amendments(
        eval_items, chunks_by_id, rerank_test, norm_rerank_test, gen_runs, gen_tax
    )

    summary = {
        "mystery_1_multi_clause": m1,
        "mystery_2_romanized_gap": m2,
        "mystery_3_naive_rrf_collapse": m3,
        "structural_schedules_and_amendments": struct_audit,
        "generation_failure_taxonomy": {
            k: {kk: vv for kk, vv in v.items() if kk != "failure_cases"}
            for k, v in gen_tax.items()
        },
        "sample_failure_cases": {
            "gemini": gen_tax["gemini"]["failure_cases"],
            "qwen": gen_tax["qwen"]["failure_cases"],
        },
    }

    out_path = ROOT / "results/error_analysis_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print crisp terminal report
    print("=== MYSTERY #1: MULTI-CLAUSE FALSE REFUSALS ===")
    for k in ("gemini", "qwen"):
        d = m1[k]
        print(
            f"  {k:6s}: total={d['total_multi_clause_queries']}, "
            f"HitAny@5={d['context_hit_any_gold']} ({d['context_hit_any_rate']*100:.1f}%), "
            f"AllGold@5={d['context_all_gold']} ({d['context_all_gold_rate']*100:.1f}%), "
            f"PartialOnly={d['partial_gold_only_count']}, NoGold={d['no_gold_count']} | "
            f"Refused={d['refused_total']} ({d['false_refusal_rate']*100:.1f}%): "
            f"when_AllGold={d['refused_when_all_gold']}, "
            f"when_Partial={d['refused_when_partial_gold']}, "
            f"when_NoGold={d['refused_when_no_gold']}"
        )
    print("  Overlap:", m1["overlap_gemini_vs_qwen"])

    print("\n=== MYSTERY #2: ROMANIZED (-0.116) RESIDUAL GAP ===")
    print(
        f"  Dev={m2['mean_devanagari_ndcg10']:.4f}, NormRom={m2['mean_norm_romanized_ndcg10']:.4f}, "
        f"Gap={m2['net_gap']:+.4f}"
    )
    print("  Counts:", m2["counts"])
    print("  Gap contribution:", m2["gap_contribution"])

    print("\n=== MYSTERY #3: ENGLISH NAIVE RRF COLLAPSE ===")
    print(
        f"  Script-Aware R@5={m3['script_aware_r5']*100:.1f}% -> "
        f"Naive RRF R@5={m3['naive_rrf_r5']*100:.1f}% (drop={m3['r5_drop']*100:+.1f}%, "
        f"collapsed_queries={m3['num_collapsed_queries']})"
    )
    print("  Top culprit ASCII tokens:", m3["top_culprit_ascii_tokens"][:15])

    print("\n=== GENERATION FAILURE TAXONOMY (618 ANSWERABLE QUERIES) ===")
    for k in ("gemini", "qwen"):
        t = gen_tax[k]
        print(f"  {k:6s} (total failures={t['total_answerable_failures']}/618, unans_halluc={t['unanswerable_hallucinations']}/72):")
        for cat, cnt in sorted(t["taxonomy"].items(), key=lambda x: -x[1]):
            print(f"    {cat:45s}: {cnt:3d} ({cnt/618*100:5.1f}%)")

    print(f"\nSaved full audit JSON to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
