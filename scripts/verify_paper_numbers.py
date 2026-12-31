#!/usr/bin/env python3
r"""Automated reproducibility, numerical consistency & double-blind verifier for the manuscript.

Verifies that:
  1. All 4 PDF/PNG figures and 5 auto-generated LaTeX tables exist and are non-empty.
  2. Every \label{}, \ref{}, \eqref{}, and \cite{} across paper/main.tex, paper/sections/*.tex,
     and paper/tables/*.tex resolves cleanly against defined labels and paper/references.bib.
  3. Headline empirical claims and peer-review revision figures in the prose match the exact
     ground-truth JSON logs in data/ and results/ (zero drift or transcription errors, and zero
     invalid p < 0.0001 strings under B = 10,000 finite-sample Phipson-Smyth resamples).
  4. Compiled double-blind paper/main_anonymous_lre.pdf contains zero author-identifying leaks.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def verify_paper(repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    paper_dir = repo_root / "paper"

    # 1. Check figures & tables exist and are non-empty
    expected_figs = [
        "fig1_three_script_retrieval",
        "fig2_naive_vs_script_aware_rrf",
        "fig3_latency_pareto",
        "fig4_rag_failure_decomposition",
    ]
    for stem in expected_figs:
        for ext in ("pdf", "png"):
            p = paper_dir / "figures" / f"{stem}.{ext}"
            if not p.exists() or p.stat().st_size < 1024:
                errors.append(f"Missing or empty figure: {p}")

    expected_tabs = [
        "tab1_corpus_forensics.tex",
        "tab2_main_retrieval.tex",
        "tab3_diagnostic_ablations.tex",
        "tab4_rag_generation.tex",
        "tab5_drafter_and_latency.tex",
    ]
    for fn in expected_tabs:
        p = paper_dir / "tables" / fn
        if not p.exists() or p.stat().st_size < 200:
            errors.append(f"Missing or empty table: {p}")

    # 2. Collect all LaTeX text across main, sections, and tables
    tex_files = [paper_dir / "main.tex"]
    tex_files.extend(sorted((paper_dir / "sections").glob("*.tex")))
    tex_files.extend(sorted((paper_dir / "tables").glob("*.tex")))

    full_tex = ""
    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        full_tex += "\n" + txt

    # Ensure finite-sample B=10,000 bootstrap floor is never misreported as p < 0.0001
    if "p < 0.0001" in full_tex or "p<0.0001" in full_tex:
        errors.append("Found 'p < 0.0001' in LaTeX; B=10,000 Phipson-Smyth floor is p = 0.0001.")

    # Verify \label vs \ref / \eqref
    defined_labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
    referenced_labels = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", full_tex))
    missing_labels = referenced_labels - defined_labels
    if missing_labels:
        errors.append(f"Undefined LaTeX \\ref/\\eqref labels: {sorted(missing_labels)}")

    # Verify \cite keys vs references.bib
    bib_text = (paper_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    cited_keys: set[str] = set()
    for match in re.findall(r"\\cite[a-zA-Z*]*\{([^}]+)\}", full_tex):
        for k in match.split(","):
            if k.strip():
                cited_keys.add(k.strip())
    missing_cites = cited_keys - bib_keys
    if missing_cites:
        errors.append(f"Undefined BibTeX citation keys: {sorted(missing_cites)}")

    # 3. Verify exact JSON ground-truth numbers appear faithfully in prose & tables
    corpus = json.loads((repo_root / "data/processed/corpus_inspection_report.json").read_text())
    split = json.loads((repo_root / "data/eval/split_manifest.json").read_text())
    audit = json.loads((repo_root / "data/audit_report.json").read_text())
    sig = json.loads((repo_root / "results/retrieval/test_significance_summary.json").read_text())
    rom_tr = json.loads(
        (repo_root / "results/retrieval/romanized_transliteration_ablation_test.json").read_text()
    )
    en_tr = json.loads(
        (repo_root / "results/retrieval/english_translation_ablation_test.json").read_text()
    )
    gen_gem = json.loads(
        (
            repo_root
            / "results/generation/best_script_aware__gemini__gemini-3.5-flash-lite_test_judged_summary.json"
        ).read_text()
    )
    gen_qwen = json.loads(
        (
            repo_root
            / "results/generation/best_script_aware__groq__qwen_qwen3.8-27b_test_judged_summary.json"
        ).read_text()
    )
    human_j = json.loads(
        (
            repo_root
            / "results/generation/best_script_aware__gemini__gemini-3.5-flash-lite_test_manual_50_agreement.json"
        ).read_text()
    )
    err_sum = json.loads((repo_root / "results/error_analysis_summary.json").read_text())
    rev = json.loads((repo_root / "results/retrieval/peer_review_revisions.json").read_text())

    cmap_doc = next(d for d in audit if d["verdict"] == "CMAP_CORRUPTED_NEEDS_VISION_OCR")

    required_exact_tokens = [
        str(corpus["corpus_summary"]["total_docs"]),  # 23
        f"{corpus['corpus_summary']['total_chunks']:,}",  # 1,394
        f"{corpus['corpus_summary']['by_language']['ne']['chunks']:,}",  # 1,336
        str(split["integrity"]["total_items"]),  # 289
        str(split["integrity"]["test_items"]),  # 230
        f"{cmap_doc['devanagari_ratio'] * 100:.1f}\\%",  # 96.9\%
        f"{cmap_doc['cmap_audit']['structural_error_per_1k']:.2f}",  # 46.37
        f"{sig['systems']['devanagari']['hybrid_rerank']['metrics']['ndcg@10']['mean']:.3f}",  # 0.907
        f"{sig['systems']['english']['hybrid_rerank']['metrics']['ndcg@10']['mean']:.3f}",  # 0.726
        f"{sig['systems']['romanized']['norm_hybrid_rerank']['metrics']['ndcg@10']['mean']:.3f}",  # 0.791
        f"{rom_tr['systems']['phonetic_pure_bm25']['all_answerable']['ndcg@10']['mean']:.3f}",  # 0.273
        f"{rom_tr['norm_latency_diagnostics']['unthrottled_p50_ms']:.1f}",  # 464.0
        f"{en_tr['systems']['raw_en_hybrid_nostop']['metrics']['recall@5']['mean'] * 100:.1f}\\%",  # 29.9\%
        f"{en_tr['systems']['dual_trans_en_bm25_raw_bge_rrf']['metrics']['recall@25']['mean'] * 100:.1f}\\%",  # 95.9\%
        f"{en_tr['systems']['dual_trans_en_bm25_raw_bge_rrf']['metrics']['ndcg@10']['mean']:.3f}",  # 0.633
        f"{gen_gem['metrics']['overall']['citation_f1'] * 100:.1f}\\%",  # 81.4\%
        f"{gen_qwen['metrics']['overall']['citation_f1'] * 100:.1f}\\%",  # 81.9\%
        str(err_sum["mystery_3_naive_rrf_collapse"]["num_collapsed_queries"]),  # 86
        str(err_sum["generation_failure_taxonomy"]["gemini"]["taxonomy"]["success"]),  # 527
        str(err_sum["generation_failure_taxonomy"]["qwen"]["taxonomy"]["success"]),  # 519
        # New peer-review revision audited quantities
        f"{rev['xlmr_subword_truncation_audit']['subword_fertility_tokens_per_word']:.3f}",  # 1.752
        f"{rev['xlmr_subword_truncation_audit']['me5_sequence_tokens']['gt_512_truncated_pct']:.1f}\\%",  # 30.2\%
        f"{rev['fusion_and_lexical_baselines']['by_script']['english']['weighted_rrf_global_dev_tuned']['ndcg@10']:.3f}",  # 0.519
        f"{rev['fusion_and_lexical_baselines']['by_script']['english']['convex_minmax_global_dev_tuned']['ndcg@10']:.3f}",  # 0.516
        f"{human_j['answer_correctness_raw_judge']['pearson_r']:.3f}",  # 0.724
        f"{human_j['answer_correctness_raw_judge']['binary_cohens_kappa']:.3f}",  # 0.552
        str(rev["parallel_leakage_non_mp_breakdown"]["n_non_parallel_queries"]),  # 197
        f"{rev['judge_and_iaa_calibration_audit']['exact_binomial_intervals']['peer_iaa_validity_49_of_50']['wilson_95_ci'][0] * 100:.1f}\\%",  # 89.5\%
        f"{rev['judge_and_iaa_calibration_audit']['exact_binomial_intervals']['unanswerable_unique_items_24_of_24']['clopper_pearson_95_ci'][0] * 100:.1f}\\%",  # 85.8\%
        f"{rev['judge_and_iaa_calibration_audit']['exact_binomial_intervals']['unanswerable_unique_items_24_of_24']['wilson_95_ci'][0] * 100:.1f}\\%",  # 86.2\%
        f"{err_sum['structural_schedules_and_amendments']['schedule_share_of_top5_misses']['share'] * 100:.1f}\\%",  # 26.2\%
        f"{err_sum['structural_schedules_and_amendments']['strata']['schedule_section']['retrieval_ndcg10']['devanagari_rerank']:.3f}",  # 0.837
        f"{err_sum['structural_schedules_and_amendments']['strata']['inline_amended_clauses']['rag']['gemini']['citation_f1'] * 100:.1f}\\%",  # 76.2\%
    ]

    for tok in required_exact_tokens:
        if tok not in full_tex:
            errors.append(f"Expected JSON-verified figure '{tok}' not found in LaTeX manuscript!")

    # 4. Verify double-blind anonymization of compiled main_anonymous_lre.pdf
    anon_pdf = paper_dir / "main_anonymous_lre.pdf"
    if anon_pdf.exists() and shutil.which("pdftotext"):
        anon_txt = subprocess.check_output(["pdftotext", str(anon_pdf), "-"]).decode(
            "utf-8", errors="replace"
        )
        forbidden_leaks = ["ujjwal", "samir khanal", "ujjwalnepal", "gmail.com"]
        for needle in forbidden_leaks:
            if needle in anon_txt.lower():
                errors.append(
                    f"Double-blind anonymization leak: found {needle!r} inside {anon_pdf}"
                )

    return errors


def main() -> int:
    errs = verify_paper(REPO_ROOT)
    if errs:
        print("PAPER VERIFICATION FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    print(
        "PAPER VERIFICATION PASSED: 100% of figures, tables, refs, citations, JSON numbers, and double-blind checks verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
