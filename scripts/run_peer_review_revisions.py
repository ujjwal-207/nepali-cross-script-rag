#!/usr/bin/env python3
"""Comprehensive 100% Offline Peer-Review Revision Analyses & Diagnostic Audits.

Computes deterministic, reproducible metrics from local corpus chunks, raw PDFs,
FAISS/NumPy dense embeddings, and frozen test/dev JSONL artifacts (zero external
API calls) to address all empirical peer-review questions:

  1. Fusion & Lexical Index Baselines (M1 & M2):
     - Dev-tuned Weighted RRF (global weight & per-script weight tuned strictly
       on dev.jsonl, evaluated once on test.jsonl).
     - Dev-tuned Convex Linear Score Combination (min-max normalized BM25 + Dense,
       per Bruch et al., TOIS 2023).
     - ASCII-Alpha-Stripped BM25 + RRF (stripping [a-zA-Z]+ Latin words while
       preserving 0-9 numerals) and Full-ASCII-Stripped BM25 + RRF (stripping
       all [a-zA-Z0-9]+ tokens).
     - Explicit Devanagari BM25 (0.786) vs. Script-Aware RRF (0.754) paired test
       and candidate-pool Recall@{1,5,10,25} breakdown.

  2. Romanized Provenance, Code-Mixing Validation & Orthographic Perturbations (M3, M4, Q1, Q5):
     - Disaggregation of all Romanized pipelines across human_authored (n=22:
       5 single-clause, 17 multi-clause) vs. llm_draft_human_verified (n=184:
       141 gpt-oss-120b, 43 Qwen3.8-27B).
     - Independent English-lexicon token-share validation of code_mixed_romanized
       and regression/correlation of LLM-vs-rule gain against continuous English
       token fraction.
     - Query-to-gold-quote lexical overlap audit across provenance strata.
     - Token-level edit profile of the 41x3 author-crafted orthographic variants.

  3. Judge Calibration, IAA & Exact Binomial CIs (M5 & M6):
     - Raw-judge vs. E2E refusal-penalized agreement on all n=50 rated Gemini
       outputs AND on the n=33 non-refusal subset.
     - Exact Clopper-Pearson & Wilson 95% CIs for 49/50 peer validity, 24/24
       unique unanswerable items (72/72 query-script runs), and prevalence-aware
       base-rate expected agreement for answerability kappa.

  4. Cluster-Robust Paired Bootstrap & Holm-Bonferroni Multiplicity Control (M7):
     - Cluster-bootstrap CIs and two-sided p-values clustered by gold-chunk
       connected components (G=123 clusters across n=206 answerable test items)
       alongside Holm-Bonferroni step-down adjusted p-values.

  5. PDF ToUnicode CMap Byte Audit & XLM-R 512-Token Truncation Audit (M8, Q2):
     - Embedded PDF ToUnicode CMap glyph-collision counts on nrb_mp_2083_84_ne.pdf
       and 67/67 numeric multiset preservation check vs. OCR output.
     - Exact XLM-RoBERTa Unigram SentencePiece subword token lengths across all
       1,336 Nepali chunks (and 58 English chunks), exact >512 truncation rate
       for multilingual-e5-large, and <=512 vs. >512 gold-chunk retrieval split.

  6. Bilingual Parallel-Corpus Equivalence & Fine-Grained Breakdowns (Issues 4 & 7, Q3):
     - Parallel leakage audit split across the 197 non-Monetary-Policy queries
       (95.6%) vs. 9 parallel Monetary Policy queries, plus bilingual-equivalent
       nDCG@10.
     - Full retrieval & RAG breakdowns by question_type, source_authority, and
       difficulty.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import subprocess
import sys
import unicodedata
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retrieval_metrics import evaluate_retrieval, ndcg_at_k, recall_at_k
from src.evaluation.significance import (
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_ci,
    clopper_pearson_ci,
    cluster_paired_bootstrap_test,
    extract_per_query_vector,
    holm_bonferroni_correction,
    paired_bootstrap_test,
    wilson_score_ci,
)
from src.evaluation.split_eval import build_chunk_disjoint_groups
from src.retrieval.bm25 import BM25Retriever, RetrievedChunk, load_corpus, tokenize
from src.retrieval.dense import DenseRetriever, l2_normalize
from src.retrieval.hybrid import has_devanagari_script, reciprocal_rank_fusion
from src.retrieval.roman_transliterator import DeterministicRomanTransliterator

XLMR_TOKENIZER_CANDIDATES = [
    Path.home()
    / ".cache/huggingface/hub/models--xlm-roberta-base/snapshots/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089/tokenizer.json",
]

# Deterministic English financial/regulatory & function lexicon for independent code-mix audit
INDEPENDENT_EN_LEXICON = frozenset(
    """
    margin trading facility share shares limit percent percentage bank banking broker
    brokers policy rate rates ratio ipo fpo fund mutual directive unified monetary
    board license licence licensing capital minimum maximum loan loans interest
    deposit depository settlement clearing listing delisting suspension circuit
    breaker market index nepse sebon nrb cdsc cds act regulation bylaw bylaws
    governance audit auditor dividend bonus right rights issue public prospectus
    underwriter merchant banker credit rating agency liquidity corridor slf crr
    slr Tier tier core primary supplementary paid up net worth collateral Single
    single obligor borrower borrowers fiscal year annual quarterly review midterm
    payment system psp pso wallet qr rtgs electronic transaction fee fees penalty
    fine timeline days months hours lock in promoter promoters director directors
    committee chief executive officer ceo investor investors client clients account
    demat beneficiary boid insurance claim tax cryptocurrency exchange foreign
    currency commercial development finance microfinance class
    """.lower().split()
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_stripped_bm25(
    chunks: list[dict[str, Any]],
    *,
    strip_mode: str,
) -> tuple[BM25Retriever, Any]:
    """Build a BM25 index over chunks with Latin-alpha or full-ASCII tokens stripped."""
    if strip_mode == "strip_ascii_alpha":
        pat = re.compile(r"[A-Za-z]+")
    elif strip_mode == "strip_all_ascii":
        pat = re.compile(r"[A-Za-z0-9]+")
    else:
        raise ValueError(f"Unknown strip_mode={strip_mode!r}")

    def clean_text(t: str) -> str:
        norm = unicodedata.normalize("NFC", t).translate(
            str.maketrans("०१२३४५६७८९", "0123456789")
        )
        return pat.sub(" ", norm)

    modified_chunks = [{**c, "text": clean_text(c["text"])} for c in chunks]
    return BM25Retriever(modified_chunks), clean_text


def convex_minmax_fusion(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    chunk_ids: list[str],
    *,
    alpha_bm25: float,
    top_k: int = 25,
) -> list[str]:
    """Min-max normalized convex score combination (Bruch et al., TOIS 2023)."""
    b_max = float(bm25_scores.max()) if bm25_scores.size else 0.0
    b_min = float(bm25_scores.min()) if bm25_scores.size else 0.0
    if b_max > b_min and b_max > 0.0:
        b_norm = (bm25_scores - b_min) / (b_max - b_min)
    else:
        b_norm = np.zeros_like(bm25_scores)

    d_max = float(dense_scores.max()) if dense_scores.size else 0.0
    d_min = float(dense_scores.min()) if dense_scores.size else 0.0
    if d_max > d_min:
        d_norm = (dense_scores - d_min) / (d_max - d_min)
    else:
        d_norm = np.zeros_like(dense_scores)

    comb = alpha_bm25 * b_norm + (1.0 - alpha_bm25) * d_norm
    idx = np.argsort(-comb, kind="mergesort")[:top_k]
    return [chunk_ids[int(i)] for i in idx]


def audit_pdf_cmap(pdf_path: Path, extracted_ocr_path: Path) -> dict[str, Any]:
    """Inspect embedded PDF ToUnicode CMap streams and numeric preservation."""
    pdf_bytes = pdf_path.read_bytes()
    objs: dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", pdf_bytes, flags=re.S):
        objs[int(m.group(1))] = m.group(2)

    fonts_summary: list[dict[str, Any]] = []
    total_collisions = 0
    for oid, body in sorted(objs.items()):
        if b"/ToUnicode" not in body:
            continue
        fn = re.search(rb"/BaseFont\s*/([^\s/<>]+)", body)
        tu = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", body)
        if not (fn and tu):
            continue
        font_name = fn.group(1).decode("latin1")
        tu_id = int(tu.group(1))
        t_body = objs.get(tu_id, b"")
        sm = re.search(rb"stream\r?\n(.*?)endstream", t_body, flags=re.S)
        dec = b""
        if sm:
            raw = sm.group(1).strip(b"\r\n")
            try:
                dec = zlib.decompress(raw)
            except Exception:
                dec = raw
        txt = dec.decode("latin1", errors="replace")
        pairs = re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", txt)
        rngs = re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", txt)
        t2g: dict[str, list[str]] = {}
        for g, u in pairs:
            t2g.setdefault(u.upper(), []).append(g.upper())
        collisions = {
            f"U+{u}": {"char": "".join(chr(int(u[i:i+4], 16)) for i in range(0, len(u), 4)), "gids": gs}
            for u, gs in t2g.items()
            if len(gs) > 1
        }
        total_collisions += len(collisions)
        fonts_summary.append(
            {
                "font_obj": oid,
                "base_font": font_name,
                "tounicode_obj": tu_id,
                "bfchar_count": len(pairs),
                "bfrange_count": len(rngs),
                "many_to_one_collisions": collisions,
            }
        )

    raw_txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"]).decode(
        "utf-8", errors="replace"
    )
    ocr_pages = load_jsonl(extracted_ocr_path)
    ocr_txt = "\n".join(p["text"] for p in ocr_pages)
    digit_map = str.maketrans("०१२३४५६७८९", "0123456789")
    raw_nums = re.findall(r"\d+(?:\.\d+)?", raw_txt.translate(digit_map))
    ocr_nums = re.findall(r"\d+(?:\.\d+)?", ocr_txt.translate(digit_map))
    c_raw, c_ocr = Counter(raw_nums), Counter(ocr_nums)
    overlap = sum((c_raw & c_ocr).values())

    return {
        "pdf_path": str(pdf_path),
        "embedded_tounicode_fonts": len(fonts_summary),
        "total_many_to_one_codepoint_collisions": total_collisions,
        "fonts": fonts_summary,
        "numeric_token_fidelity": {
            "raw_numeric_tokens": len(raw_nums),
            "ocr_numeric_tokens": len(ocr_nums),
            "exact_multiset_matches": overlap,
            "exact_match_rate": round(overlap / max(1, len(raw_nums)), 4),
        },
    }


def audit_xlmr_subword_truncation(
    chunks: list[dict[str, Any]],
    test_ans_items: list[dict[str, Any]],
    bge_test: dict[str, Any],
    me5_test: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact XLM-RoBERTa Unigram SentencePiece token lengths & truncation impact."""
    tok_path = next((p for p in XLMR_TOKENIZER_CANDIDATES if p.exists()), None)
    if tok_path is None:
        raise FileNotFoundError("Cached XLM-RoBERTa tokenizer.json not found.")

    tj = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab_list = tj["model"]["vocab"]
    unk_id = tj["model"]["unk_id"]
    unk_score = float(vocab_list[unk_id][1]) - 10.0

    piece_scores: dict[str, float] = {}
    max_piece_len = 0
    for idx, (piece, score) in enumerate(vocab_list):
        if idx in (0, 1, 2, 3):
            continue
        piece_scores[piece] = float(score)
        if len(piece) > max_piece_len:
            max_piece_len = len(piece)

    sp_u = "\u2581"

    def encode_pieces(text: str) -> list[str]:
        norm = unicodedata.normalize("NFKC", text)
        norm = re.sub(r"\s+", " ", norm.strip())
        if not norm:
            return []
        s = sp_u + norm.replace(" ", sp_u)
        n = len(s)
        best_sc = [-1e18] * (n + 1)
        best_prv = [0] * (n + 1)
        best_sc[0] = 0.0
        for i in range(n):
            base = best_sc[i]
            if base <= -1e17:
                continue
            lim = min(n, i + max_piece_len)
            matched_one = False
            for j in range(i + 1, lim + 1):
                sc = piece_scores.get(s[i:j])
                if sc is not None:
                    if j == i + 1:
                        matched_one = True
                    cand = base + sc
                    if cand > best_sc[j]:
                        best_sc[j] = cand
                        best_prv[j] = i
            if not matched_one:
                cand = base + unk_score
                if cand > best_sc[i + 1]:
                    best_sc[i + 1] = cand
                    best_prv[i + 1] = i
        out: list[str] = []
        cur = n
        while cur > 0:
            prv = best_prv[cur]
            out.append(s[prv:cur])
            cur = prv
        out.reverse()
        return out

    prefix_len = len(encode_pieces("passage:"))  # 2 pieces: '▁passage', ':'
    ne_chunks = [c for c in chunks if c["language"] == "ne"]
    en_chunks = [c for c in chunks if c["language"] == "en"]

    ne_me5_len_by_cid: dict[str, int] = {}
    ne_me5_lens: list[int] = []
    ne_bge_lens: list[int] = []
    ne_words: list[int] = []

    for c in ne_chunks:
        n_pcs = len(encode_pieces(c["text"]))
        bge_len = n_pcs + 2  # <s> ... </s>
        me5_len = n_pcs + prefix_len + 2  # <s> passage: ... </s>
        ne_me5_len_by_cid[c["chunk_id"]] = me5_len
        ne_bge_lens.append(bge_len)
        ne_me5_lens.append(me5_len)
        ne_words.append(int(c["word_count"]))

    en_me5_lens = [len(encode_pieces(c["text"])) + prefix_len + 2 for c in en_chunks]
    s_ne = sorted(ne_me5_lens)
    over_512_me5 = sum(x > 512 for x in ne_me5_lens)
    over_340_words_ne = sum(w > 340 for w in ne_words)

    le512_qids = [
        it["qid"]
        for it in test_ans_items
        if all(ne_me5_len_by_cid[cid] <= 512 for cid in it["gold_chunk_ids"])
    ]
    gt512_qids = [
        it["qid"]
        for it in test_ans_items
        if any(ne_me5_len_by_cid[cid] > 512 for cid in it["gold_chunk_ids"])
    ]

    stratified_comparison: dict[str, Any] = {}
    for sc in ("devanagari", "english", "romanized"):
        b_pq = bge_test["scripts"][sc]["metrics"]["per_query"]
        m_pq = me5_test["scripts"][sc]["metrics"]["per_query"]
        sc_entry: dict[str, Any] = {}
        for sub_key, qlist in (
            ("all_206", [it["qid"] for it in test_ans_items]),
            ("gold_le_512_tokens", le512_qids),
            ("gold_gt_512_tokens", gt512_qids),
        ):
            _, vb = extract_per_query_vector(b_pq, "ndcg@10", qids=qlist)
            _, vm = extract_per_query_vector(m_pq, "ndcg@10", qids=qlist)
            pt = paired_bootstrap_test(
                vm, vb, metric="ndcg@10", system_a="mE5-large", system_b="BGE-M3"
            )
            sc_entry[sub_key] = {
                "n_queries": len(qlist),
                "bge_m3_ndcg10": round(pt.mean_b, 4),
                "me5_large_ndcg10": round(pt.mean_a, 4),
                "delta_bge_minus_me5": round(pt.delta, 4),
                "p_value": round(pt.p_value, 4),
            }
        stratified_comparison[sc] = sc_entry

    return {
        "nepali_chunks_n": len(ne_chunks),
        "nepali_word_stats": {
            "min": min(ne_words),
            "median": float(statistics.median(ne_words)),
            "mean": round(statistics.mean(ne_words), 2),
            "max": max(ne_words),
            "gt_340_stub_merged_count": over_340_words_ne,
            "gt_340_stub_merged_pct": round(over_340_words_ne / len(ne_chunks) * 100.0, 2),
        },
        "english_word_max": max(int(c["word_count"]) for c in en_chunks),
        "subword_fertility_tokens_per_word": round(
            sum(x - 2 for x in ne_bge_lens) / sum(ne_words), 3
        ),
        "me5_sequence_tokens": {
            "min": s_ne[0],
            "p10": s_ne[int(0.10 * len(s_ne))],
            "median": float(statistics.median(s_ne)),
            "mean": round(statistics.mean(s_ne), 1),
            "p90": s_ne[int(0.90 * len(s_ne))],
            "max": s_ne[-1],
            "le_512_count": len(ne_chunks) - over_512_me5,
            "le_512_pct": round((len(ne_chunks) - over_512_me5) / len(ne_chunks) * 100.0, 2),
            "gt_512_truncated_count": over_512_me5,
            "gt_512_truncated_pct": round(over_512_me5 / len(ne_chunks) * 100.0, 2),
            "gt_2048_bge_truncated_count": sum(x > 2048 for x in ne_bge_lens),
        },
        "english_chunks_gt_512_count": sum(x > 512 for x in en_me5_lens),
        "test_gold_le_512_queries": len(le512_qids),
        "test_gold_gt_512_queries": len(gt512_qids),
        "bge_vs_me5_by_truncation_stratum": stratified_comparison,
    }


def main() -> int:
    chunks_all = load_jsonl(ROOT / "data/processed/chunks.jsonl")
    ne_chunks = load_corpus(ROOT / "data/processed/chunks.jsonl", languages=("ne",))
    dev_items = load_jsonl(ROOT / "data/eval/dev.jsonl")
    test_items = load_jsonl(ROOT / "data/eval/test.jsonl")

    dev_ans = [it for it in dev_items if it["question_type"] != "unanswerable"]
    test_ans = [it for it in test_items if it["question_type"] != "unanswerable"]
    test_ans_qids = [it["qid"] for it in test_ans]
    dev_ans_qids = [it["qid"] for it in dev_ans]

    # Load frozen retrieval artifacts
    res_dir = ROOT / "results/retrieval"
    bm25_test = json.loads((res_dir / "bm25_test.json").read_text(encoding="utf-8"))
    bge_test = json.loads((res_dir / "dense_bge-m3_test.json").read_text(encoding="utf-8"))
    me5_test = json.loads(
        (res_dir / "dense_multilingual-e5-large_test.json").read_text(encoding="utf-8")
    )
    naive_test = json.loads((res_dir / "hybrid_rrf_bge-m3_test.json").read_text(encoding="utf-8"))
    aware_test = json.loads(
        (res_dir / "hybrid_rrf_script_aware_bge-m3_test.json").read_text(encoding="utf-8")
    )
    rerank_test = json.loads(
        (res_dir / "rerank_bge-reranker-v2-m3_test.json").read_text(encoding="utf-8")
    )
    norm_bm25_test = json.loads(
        (res_dir / "bm25_norm_romanized_test.json").read_text(encoding="utf-8")
    )
    norm_rerank_test = json.loads(
        (res_dir / "norm_romanized_bge-m3_rerank_test.json").read_text(encoding="utf-8")
    )
    norm_q_raw = json.loads(
        (res_dir / "normalized_queries_qwen_qwen3.8-27b_test.json").read_text(encoding="utf-8")
    )
    rom_ablation = json.loads(
        (res_dir / "romanized_transliteration_ablation_test.json").read_text(encoding="utf-8")
    )
    en_ablation = json.loads(
        (res_dir / "english_translation_ablation_test.json").read_text(encoding="utf-8")
    )

    # 1. Fusion & Lexical Index Baselines (M1 & M2)
    bm25 = BM25Retriever(ne_chunks)
    bm25_no_alpha, clean_no_alpha = build_stripped_bm25(ne_chunks, strip_mode="strip_ascii_alpha")
    bm25_no_ascii, clean_no_ascii = build_stripped_bm25(ne_chunks, strip_mode="strip_all_ascii")

    bge_dir = ROOT / "data/processed/embeddings/bge-m3"
    dense_bge = DenseRetriever.from_artifacts(bge_dir, ROOT / "data/processed/chunks.jsonl")
    dev_npz = np.load(bge_dir / "dev_query_embeddings.npz", allow_pickle=True)
    test_npz = np.load(bge_dir / "test_query_embeddings.npz", allow_pickle=True)
    dev_idx = {str(q): i for i, q in enumerate(dev_npz["qids"].tolist())}
    test_idx = {str(q): i for i, q in enumerate(test_npz["qids"].tolist())}

    script_fields = [
        ("devanagari", "query_devanagari"),
        ("romanized", "query_romanized"),
        ("english", "query_english"),
    ]

    # Precompute dev & test top-100 lists and full score vectors for grid-tuning on dev
    weight_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0]
    alpha_grid = [round(x * 0.05, 2) for x in range(21)]

    dev_b_hits: dict[str, dict[str, list[RetrievedChunk]]] = {s: {} for s, _ in script_fields}
    dev_d_hits: dict[str, dict[str, list[RetrievedChunk]]] = {s: {} for s, _ in script_fields}
    dev_b_scores: dict[str, dict[str, np.ndarray]] = {s: {} for s, _ in script_fields}
    dev_d_scores: dict[str, dict[str, np.ndarray]] = {s: {} for s, _ in script_fields}

    for sc, qf in script_fields:
        vecs = l2_normalize(dev_npz[sc])
        for it in dev_ans:
            qid = it["qid"]
            q_txt = it[qf]
            dev_b_hits[sc][qid] = bm25.retrieve(q_txt, top_k=100)
            v = vecs[dev_idx[qid]]
            dev_d_hits[sc][qid] = dense_bge.retrieve_by_vector(v, top_k=100)
            dev_b_scores[sc][qid] = bm25.score_all(q_txt)
            dev_d_scores[sc][qid] = np.asarray(dense_bge.embeddings @ v, dtype=np.float64)

    # Tune Weighted RRF on dev (both global single weight across all 3 scripts and per-script)
    best_global_w = 0.0
    best_global_dev_ndcg = -1.0
    best_per_script_w: dict[str, float] = {}
    for sc, _ in script_fields:
        best_w_sc = 0.0
        best_sc_val = -1.0
        for w in weight_grid:
            ranks = {
                it["qid"]: [
                    h.chunk_id
                    for h in reciprocal_rank_fusion(
                        dev_b_hits[sc][it["qid"]],
                        dev_d_hits[sc][it["qid"]],
                        rrf_k=60,
                        bm25_weight=w,
                        dense_weight=1.0,
                        drop_zero_score_lexical=True,
                        top_k=10,
                    )
                ]
                for it in dev_ans
            }
            val = evaluate_retrieval(dev_items, ranks)["summary"]["ndcg@10"]
            if val > best_sc_val:
                best_sc_val = val
                best_w_sc = w
        best_per_script_w[sc] = best_w_sc

    for w in weight_grid:
        sc_vals = []
        for sc, _ in script_fields:
            ranks = {
                it["qid"]: [
                    h.chunk_id
                    for h in reciprocal_rank_fusion(
                        dev_b_hits[sc][it["qid"]],
                        dev_d_hits[sc][it["qid"]],
                        rrf_k=60,
                        bm25_weight=w,
                        dense_weight=1.0,
                        drop_zero_score_lexical=True,
                        top_k=10,
                    )
                ]
                for it in dev_ans
            }
            sc_vals.append(evaluate_retrieval(dev_items, ranks)["summary"]["ndcg@10"])
        mean_val = sum(sc_vals) / len(sc_vals)
        if mean_val > best_global_dev_ndcg:
            best_global_dev_ndcg = mean_val
            best_global_w = w

    # Tune Convex Min-Max Score Fusion on dev (global alpha and per-script alpha)
    best_global_alpha = 0.0
    best_global_alpha_ndcg = -1.0
    best_per_script_alpha: dict[str, float] = {}
    for sc, _ in script_fields:
        best_a = 0.0
        best_v = -1.0
        for a in alpha_grid:
            ranks = {
                it["qid"]: convex_minmax_fusion(
                    dev_b_scores[sc][it["qid"]],
                    dev_d_scores[sc][it["qid"]],
                    bm25.chunk_ids,
                    alpha_bm25=a,
                    top_k=10,
                )
                for it in dev_ans
            }
            val = evaluate_retrieval(dev_items, ranks)["summary"]["ndcg@10"]
            if val > best_v:
                best_v = val
                best_a = a
        best_per_script_alpha[sc] = best_a

    for a in alpha_grid:
        sc_vals = []
        for sc, _ in script_fields:
            ranks = {
                it["qid"]: convex_minmax_fusion(
                    dev_b_scores[sc][it["qid"]],
                    dev_d_scores[sc][it["qid"]],
                    bm25.chunk_ids,
                    alpha_bm25=a,
                    top_k=10,
                )
                for it in dev_ans
            }
            sc_vals.append(evaluate_retrieval(dev_items, ranks)["summary"]["ndcg@10"])
        mv = sum(sc_vals) / len(sc_vals)
        if mv > best_global_alpha_ndcg:
            best_global_alpha_ndcg = mv
            best_global_alpha = a

    # Evaluate all new fusion & lexical baselines on frozen test.jsonl
    fusion_baselines_test: dict[str, Any] = {
        "dev_tuned_hyperparameters": {
            "weighted_rrf_global_w_bm25": best_global_w,
            "weighted_rrf_per_script_w_bm25": best_per_script_w,
            "convex_minmax_global_alpha_bm25": best_global_alpha,
            "convex_minmax_per_script_alpha_bm25": best_per_script_alpha,
        },
        "by_script": {},
    }

    for sc, qf in script_fields:
        vecs = l2_normalize(test_npz[sc])
        ranks_w_global: dict[str, list[str]] = {}
        ranks_w_script: dict[str, list[str]] = {}
        ranks_conv_global: dict[str, list[str]] = {}
        ranks_conv_script: dict[str, list[str]] = {}
        ranks_no_alpha_bm25: dict[str, list[str]] = {}
        ranks_no_alpha_rrf: dict[str, list[str]] = {}
        ranks_no_ascii_bm25: dict[str, list[str]] = {}
        ranks_no_ascii_rrf: dict[str, list[str]] = {}
        ranks_bm25_25: dict[str, list[str]] = {}
        ranks_bge_25: dict[str, list[str]] = {}

        for it in test_ans:
            qid = it["qid"]
            q_txt = it[qf]
            v = vecs[test_idx[qid]]
            b_hits = bm25.retrieve(q_txt, top_k=100)
            d_hits = dense_bge.retrieve_by_vector(v, top_k=100)
            ranks_bm25_25[qid] = [h.chunk_id for h in b_hits[:25]]
            ranks_bge_25[qid] = [h.chunk_id for h in d_hits[:25]]

            ranks_w_global[qid] = [
                h.chunk_id
                for h in reciprocal_rank_fusion(
                    b_hits,
                    d_hits,
                    rrf_k=60,
                    bm25_weight=best_global_w,
                    dense_weight=1.0,
                    drop_zero_score_lexical=True,
                    top_k=25,
                )
            ]
            ranks_w_script[qid] = [
                h.chunk_id
                for h in reciprocal_rank_fusion(
                    b_hits,
                    d_hits,
                    rrf_k=60,
                    bm25_weight=best_per_script_w[sc],
                    dense_weight=1.0,
                    drop_zero_score_lexical=True,
                    top_k=25,
                )
            ]

            b_sc = bm25.score_all(q_txt)
            d_sc = np.asarray(dense_bge.embeddings @ v, dtype=np.float64)
            ranks_conv_global[qid] = convex_minmax_fusion(
                b_sc, d_sc, bm25.chunk_ids, alpha_bm25=best_global_alpha, top_k=25
            )
            ranks_conv_script[qid] = convex_minmax_fusion(
                b_sc, d_sc, bm25.chunk_ids, alpha_bm25=best_per_script_alpha[sc], top_k=25
            )

            b_na = bm25_no_alpha.retrieve(clean_no_alpha(q_txt), top_k=100)
            ranks_no_alpha_bm25[qid] = [h.chunk_id for h in b_na[:25]]
            ranks_no_alpha_rrf[qid] = [
                h.chunk_id
                for h in reciprocal_rank_fusion(
                    b_na, d_hits, rrf_k=60, drop_zero_score_lexical=True, top_k=25
                )
            ]

            b_nas = bm25_no_ascii.retrieve(clean_no_ascii(q_txt), top_k=100)
            ranks_no_ascii_bm25[qid] = [h.chunk_id for h in b_nas[:25]]
            ranks_no_ascii_rrf[qid] = [
                h.chunk_id
                for h in reciprocal_rank_fusion(
                    b_nas, d_hits, rrf_k=60, drop_zero_score_lexical=True, top_k=25
                )
            ]

        def _eval_s(r_map: dict[str, list[str]]) -> dict[str, Any]:
            ev = evaluate_retrieval(test_items, r_map, ks=(1, 5, 10, 25), mrr_k=10, ndcg_k=10)
            _, vec = extract_per_query_vector(ev["per_query"], "ndcg@10", qids=test_ans_qids)
            ci = bootstrap_ci(vec)
            return {
                "summary": {k: round(v, 4) for k, v in ev["summary"].items()},
                "ndcg10_ci": [round(ci.ci_low, 4), round(ci.ci_high, 4)],
                "per_query": ev["per_query"],
            }

        ev_bm25_25 = _eval_s(ranks_bm25_25)
        ev_bge_25 = _eval_s(ranks_bge_25)
        ev_w_glob = _eval_s(ranks_w_global)
        ev_w_scr = _eval_s(ranks_w_script)
        ev_c_glob = _eval_s(ranks_conv_global)
        ev_c_scr = _eval_s(ranks_conv_script)
        ev_na_bm25 = _eval_s(ranks_no_alpha_bm25)
        ev_na_rrf = _eval_s(ranks_no_alpha_rrf)
        ev_nas_bm25 = _eval_s(ranks_no_ascii_bm25)
        ev_nas_rrf = _eval_s(ranks_no_ascii_rrf)

        fusion_baselines_test["by_script"][sc] = {
            "bm25_standard": {
                **ev_bm25_25["summary"],
                "ndcg10_ci": ev_bm25_25["ndcg10_ci"],
            },
            "bge_m3_dense": {
                **ev_bge_25["summary"],
                "ndcg10_ci": ev_bge_25["ndcg10_ci"],
            },
            "weighted_rrf_global_dev_tuned": {
                **ev_w_glob["summary"],
                "ndcg10_ci": ev_w_glob["ndcg10_ci"],
            },
            "weighted_rrf_per_script_dev_tuned": {
                **ev_w_scr["summary"],
                "ndcg10_ci": ev_w_scr["ndcg10_ci"],
            },
            "convex_minmax_global_dev_tuned": {
                **ev_c_glob["summary"],
                "ndcg10_ci": ev_c_glob["ndcg10_ci"],
            },
            "convex_minmax_per_script_dev_tuned": {
                **ev_c_scr["summary"],
                "ndcg10_ci": ev_c_scr["ndcg10_ci"],
            },
            "ascii_alpha_stripped_bm25": {
                **ev_na_bm25["summary"],
                "ndcg10_ci": ev_na_bm25["ndcg10_ci"],
            },
            "ascii_alpha_stripped_naive_rrf": {
                **ev_na_rrf["summary"],
                "ndcg10_ci": ev_na_rrf["ndcg10_ci"],
            },
            "full_ascii_stripped_bm25": {
                **ev_nas_bm25["summary"],
                "ndcg10_ci": ev_nas_bm25["ndcg10_ci"],
            },
            "full_ascii_stripped_naive_rrf": {
                **ev_nas_rrf["summary"],
                "ndcg10_ci": ev_nas_rrf["ndcg10_ci"],
            },
        }

    # Explicit Devanagari Hybrid RRF vs BM25 paired test & Recall@25 check
    dev_aware_ranks = {
        qid: [h["chunk_id"] for h in aware_test["scripts"]["devanagari"]["predictions"][qid]]
        for qid in test_ans_qids
    }
    ev_dev_aware_25 = evaluate_retrieval(
        test_items, dev_aware_ranks, ks=(1, 5, 10, 25), mrr_k=10, ndcg_k=10
    )
    _, v_dev_bm25 = extract_per_query_vector(
        bm25_test["scripts"]["devanagari"]["metrics"]["per_query"], "ndcg@10", qids=test_ans_qids
    )
    _, v_dev_aware = extract_per_query_vector(
        aware_test["scripts"]["devanagari"]["metrics"]["per_query"], "ndcg@10", qids=test_ans_qids
    )
    pt_dev_aware_vs_bm25 = paired_bootstrap_test(
        v_dev_bm25,
        v_dev_aware,
        metric="ndcg@10",
        system_a="Devanagari BM25",
        system_b="Devanagari Script-Aware RRF",
    )
    fusion_baselines_test["devanagari_hybrid_vs_bm25"] = {
        "bm25_ndcg10": round(pt_dev_aware_vs_bm25.mean_a, 4),
        "hybrid_aware_ndcg10": round(pt_dev_aware_vs_bm25.mean_b, 4),
        "delta_hybrid_minus_bm25": round(pt_dev_aware_vs_bm25.delta, 4),
        "ci_low": round(pt_dev_aware_vs_bm25.ci_low, 4),
        "ci_high": round(pt_dev_aware_vs_bm25.ci_high, 4),
        "p_value": round(pt_dev_aware_vs_bm25.p_value, 4),
        "hybrid_aware_recall25": round(ev_dev_aware_25["summary"]["recall@25"], 4),
    }

    # Also check what happens to LLM-Normalized Romanized BM25 if all ASCII (including acronyms/digits) is stripped!
    norm_bm25_no_ascii_ranks = {
        it["qid"]: [
            h.chunk_id
            for h in bm25_no_ascii.retrieve(
                clean_no_ascii(norm_q_raw["queries"][it["qid"]]["normalized_devanagari"]), top_k=10
            )
        ]
        for it in test_ans
    }
    ev_norm_no_ascii = evaluate_retrieval(test_items, norm_bm25_no_ascii_ranks)
    fusion_baselines_test["norm_romanized_bm25_full_ascii_stripped_ndcg10"] = round(
        ev_norm_no_ascii["summary"]["ndcg@10"], 4
    )

    # 2. Cluster-Robust Paired Bootstrap & Holm-Bonferroni (M7)
    groups = build_chunk_disjoint_groups(test_ans)
    qid_to_cluster: dict[str, str] = {}
    for g_idx, g_items in enumerate(groups):
        for it in g_items:
            qid_to_cluster[it["qid"]] = f"cluster_{g_idx:03d}"
    cluster_ids = [qid_to_cluster[q] for q in test_ans_qids]

    # Run pure phonetic transliteration per-query for cluster test
    trans_pure = DeterministicRomanTransliterator(use_glossary=False)
    pure_rom_ranks = {
        it["qid"]: [
            h.chunk_id
            for h in bm25.retrieve(trans_pure.transliterate(it["query_romanized"]).transliterated_query, top_k=10)
        ]
        for it in test_ans
    }
    pq_pure_rom = evaluate_retrieval(test_items, pure_rom_ranks)["per_query"]

    headline_pairs = [
        (
            "dev_bm25_vs_bge_m3_ndcg10",
            bm25_test["scripts"]["devanagari"]["metrics"]["per_query"],
            bge_test["scripts"]["devanagari"]["metrics"]["per_query"],
            "ndcg@10",
            True,  # swap so delta = BM25 - BGE-M3
        ),
        (
            "dev_hybrid_vs_bge_m3_ndcg10",
            bge_test["scripts"]["devanagari"]["metrics"]["per_query"],
            aware_test["scripts"]["devanagari"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "dev_hybrid_vs_bm25_ndcg10",
            bm25_test["scripts"]["devanagari"]["metrics"]["per_query"],
            aware_test["scripts"]["devanagari"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "dev_rerank_vs_hybrid_ndcg10",
            aware_test["scripts"]["devanagari"]["metrics"]["per_query"],
            rerank_test["scripts"]["devanagari"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "en_bge_m3_vs_me5_ndcg10",
            me5_test["scripts"]["english"]["metrics"]["per_query"],
            bge_test["scripts"]["english"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "en_naive_rrf_collapse_recall5",
            aware_test["scripts"]["english"]["metrics"]["per_query"],
            naive_test["scripts"]["english"]["metrics"]["per_query"],
            "recall@5",
            False,
        ),
        (
            "en_rerank_vs_aware_ndcg10",
            aware_test["scripts"]["english"]["metrics"]["per_query"],
            rerank_test["scripts"]["english"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "rom_naive_rrf_drop_recall5",
            aware_test["scripts"]["romanized"]["metrics"]["per_query"],
            naive_test["scripts"]["romanized"]["metrics"]["per_query"],
            "recall@5",
            False,
        ),
        (
            "rom_phonetic_vs_raw_bm25_ndcg10",
            bm25_test["scripts"]["romanized"]["metrics"]["per_query"],
            pq_pure_rom,
            "ndcg@10",
            False,
        ),
        (
            "rom_llm_norm_vs_phonetic_bm25_ndcg10",
            pq_pure_rom,
            norm_bm25_test["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "rom_norm_rerank_vs_raw_rerank_ndcg10",
            rerank_test["scripts"]["romanized"]["metrics"]["per_query"],
            norm_rerank_test["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
        (
            "rom_norm_rerank_vs_dev_rerank_gap_ndcg10",
            rerank_test["scripts"]["devanagari"]["metrics"]["per_query"],
            norm_rerank_test["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"],
            "ndcg@10",
            False,
        ),
    ]

    cluster_tests_raw: dict[str, dict[str, Any]] = {}
    raw_p_list: list[float] = []
    cluster_p_list: list[float] = []
    pair_keys: list[str] = []

    for key, pq_1, pq_2, m_name, swap in headline_pairs:
        pq_a, pq_b = (pq_2, pq_1) if swap else (pq_1, pq_2)
        _, va = extract_per_query_vector(pq_a, m_name, qids=test_ans_qids)
        _, vb = extract_per_query_vector(pq_b, m_name, qids=test_ans_qids)
        iid_res = paired_bootstrap_test(va, vb, metric=m_name)
        cl_res = cluster_paired_bootstrap_test(va, vb, cluster_ids, metric=m_name)
        pair_keys.append(key)
        raw_p_list.append(iid_res.p_value)
        cluster_p_list.append(cl_res.p_value)
        cluster_tests_raw[key] = {
            "metric": m_name,
            "delta": round(iid_res.delta, 4),
            "iid_ci": [round(iid_res.ci_low, 4), round(iid_res.ci_high, 4)],
            "iid_p_value": round(iid_res.p_value, 4),
            "cluster_ci": [round(cl_res.ci_low, 4), round(cl_res.ci_high, 4)],
            "cluster_p_value": round(cl_res.p_value, 4),
            "n_clusters": len(groups),
        }

    holm_iid = holm_bonferroni_correction(raw_p_list)
    holm_cluster = holm_bonferroni_correction(cluster_p_list)
    for k, hi, hc in zip(pair_keys, holm_iid, holm_cluster, strict=True):
        cluster_tests_raw[k]["holm_iid_p_value"] = round(hi, 4)
        cluster_tests_raw[k]["holm_cluster_p_value"] = round(hc, 4)

    # 3. Romanized Provenance, Code-Mix Validation & Orthographic Profile (M3, M4, Q1, Q5)
    rom_pipelines = {
        "raw_bm25": bm25_test["scripts"]["romanized"]["metrics"]["per_query"],
        "phonetic_pure_bm25": pq_pure_rom,
        "raw_bge_m3": bge_test["scripts"]["romanized"]["metrics"]["per_query"],
        "raw_rerank": rerank_test["scripts"]["romanized"]["metrics"]["per_query"],
        "llm_norm_bm25": norm_bm25_test["metrics"]["per_query"],
        "llm_norm_hybrid_rerank": norm_rerank_test["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"],
        "native_dev_rerank": rerank_test["scripts"]["devanagari"]["metrics"]["per_query"],
    }

    strata_qids = {
        "all_answerable": test_ans_qids,
        "human_authored_all": [it["qid"] for it in test_ans if it["creation_method"] == "human_authored"],
        "human_authored_single_clause": [
            it["qid"]
            for it in test_ans
            if it["creation_method"] == "human_authored" and it["question_type"] != "multi_clause"
        ],
        "human_authored_multi_clause": [
            it["qid"]
            for it in test_ans
            if it["creation_method"] == "human_authored" and it["question_type"] == "multi_clause"
        ],
        "llm_draft_human_verified_all": [
            it["qid"] for it in test_ans if it["creation_method"] == "llm_draft_human_verified"
        ],
        "gpt_oss_120b_verified": [
            it["qid"] for it in test_ans if str(it.get("draft_model")) == "groq/openai/gpt-oss-120b"
        ],
        "qwen3_8_27b_verified": [
            it["qid"] for it in test_ans if str(it.get("draft_model")) == "groq/qwen/qwen3.8-27b"
        ],
    }

    rom_by_provenance: dict[str, Any] = {}
    for st_name, qlist in strata_qids.items():
        rom_by_provenance[st_name] = {
            "n_items": len(qlist),
            "ndcg10": {
                p_name: round(
                    float(extract_per_query_vector(pq, "ndcg@10", qids=qlist)[1].mean()), 4
                )
                for p_name, pq in rom_pipelines.items()
            },
            "recall5": {
                p_name: round(
                    float(extract_per_query_vector(pq, "recall@5", qids=qlist)[1].mean()), 4
                )
                for p_name, pq in rom_pipelines.items()
            },
        }

    # Independent English-token fraction & lexical quote overlap audit
    en_fracs_true: list[float] = []
    en_fracs_false: list[float] = []
    all_en_fracs: list[float] = []
    phon_scores: list[float] = []
    llm_gains_over_phon: list[float] = []
    overlap_by_stratum: dict[str, list[float]] = {
        "human_authored": [],
        "gpt_oss_120b": [],
        "qwen3_8_27b": [],
    }

    for it in test_ans:
        qid = it["qid"]
        rom_words = re.findall(r"[a-z]+", it["query_romanized"].lower())
        en_cnt = sum(1 for w in rom_words if w in INDEPENDENT_EN_LEXICON)
        en_share = en_cnt / max(1, len(rom_words))
        all_en_fracs.append(en_share)
        if it["code_mixed_romanized"]:
            en_fracs_true.append(en_share)
        else:
            en_fracs_false.append(en_share)

        p_sc = float(pq_pure_rom[qid]["metrics"]["ndcg@10"])
        l_sc = float(norm_bm25_test["metrics"]["per_query"][qid]["metrics"]["ndcg@10"])
        phon_scores.append(p_sc)
        llm_gains_over_phon.append(l_sc - p_sc)

        q_toks = set(tokenize(it["query_devanagari"]))
        quote_toks = set(tokenize(" ".join(e["quote"] for e in it["gold_evidence_quotes"])))
        ov = len(q_toks & quote_toks) / max(1, len(q_toks))
        if it["creation_method"] == "human_authored":
            overlap_by_stratum["human_authored"].append(ov)
        elif str(it.get("draft_model")) == "groq/openai/gpt-oss-120b":
            overlap_by_stratum["gpt_oss_120b"].append(ov)
        else:
            overlap_by_stratum["qwen3_8_27b"].append(ov)

    r_phon_vs_enshare = float(np.corrcoef(all_en_fracs, phon_scores)[0, 1])
    r_gain_vs_enshare = float(np.corrcoef(all_en_fracs, llm_gains_over_phon)[0, 1])

    # Orthographic perturbation profile across the 41 answerable test items with variants
    variant_edit_rates: list[float] = []
    sub_counter: Counter[str] = Counter()
    ans_with_vars = [it for it in test_ans if it.get("query_romanized_variants")]
    for it in ans_with_vars:
        base_toks = it["query_romanized"].split()
        for var_q in it["query_romanized_variants"]:
            v_toks = var_q.split()
            diffs = sum(1 for a, b in zip(base_toks, v_toks) if a != b) + abs(
                len(base_toks) - len(v_toks)
            )
            variant_edit_rates.append(diffs / max(1, len(base_toks)))
            for a, b in zip(base_toks, v_toks):
                if a.lower() != b.lower():
                    sub_counter[f"{a.lower()}->{b.lower()}"] += 1

    provenance_and_codemix_audit = {
        "romanized_by_provenance": rom_by_provenance,
        "independent_codemix_validation": {
            "flagged_code_mixed_n": len(en_fracs_true),
            "flagged_pure_n": len(en_fracs_false),
            "mean_english_lexicon_share_when_true": round(statistics.mean(en_fracs_true), 4),
            "mean_english_lexicon_share_when_false": round(statistics.mean(en_fracs_false), 4),
            "zero_en_lexicon_rate_when_false": round(
                sum(x == 0.0 for x in en_fracs_false) / len(en_fracs_false), 4
            ),
            "positive_en_lexicon_rate_when_true": round(
                sum(x > 0.0 for x in en_fracs_true) / len(en_fracs_true), 4
            ),
            "pearson_r_phonetic_ndcg_vs_en_share": round(r_phon_vs_enshare, 4),
            "pearson_r_llm_gain_vs_en_share": round(r_gain_vs_enshare, 4),
        },
        "devanagari_query_to_gold_quote_token_overlap": {
            k: round(statistics.mean(v), 4) for k, v in overlap_by_stratum.items()
        },
        "orthographic_perturbation_profile": {
            "n_answerable_items": len(ans_with_vars),
            "n_variant_pairs": len(variant_edit_rates),
            "mean_token_edit_rate": round(statistics.mean(variant_edit_rates), 4),
            "median_token_edit_rate": round(statistics.median(variant_edit_rates), 4),
            "top_substitutions": sub_counter.most_common(12),
        },
    }

    # 4. Judge Calibration (Non-Refusal Disaggregation) & Exact Binomial CIs (M5 & M6)
    manual_csv_path = (
        ROOT
        / "results/generation/best_script_aware__gemini__gemini-3.5-flash-lite_test_manual_50.csv"
    )
    manual_rows = list(csv.DictReader(manual_csv_path.open("r", encoding="utf-8", newline="")))
    non_ref_rows = [r for r in manual_rows if r["is_refusal"].strip().lower() != "true"]
    ans_non_ref_rows = [
        r
        for r in non_ref_rows
        if r["question_type"].strip() != "unanswerable"
    ]

    def _corr_and_agree(rows: list[dict[str, str]], j_col: str, h_col: str) -> dict[str, Any]:
        jv = np.asarray([float(r[j_col]) for r in rows], dtype=np.float64)
        hv = np.asarray([float(r[h_col]) for r in rows], dtype=np.float64)
        exact = float(np.mean(jv == hv))
        within1 = float(np.mean(np.abs(jv - hv) <= 1.0))
        mae = float(np.mean(np.abs(jv - hv)))
        pr = float(np.corrcoef(jv, hv)[0, 1]) if np.std(jv) > 0 and np.std(hv) > 0 else 0.0
        jb = (jv >= 4.0).astype(int)
        hb = (hv >= 4.0).astype(int)
        po = float(np.mean(jb == hb))
        pe = float(np.mean(jb == 1) * np.mean(hb == 1) + np.mean(jb == 0) * np.mean(hb == 0))
        kap = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
        return {
            "n": len(rows),
            "exact_agreement": round(exact, 4),
            "within_1_agreement": round(within1, 4),
            "mae": round(mae, 4),
            "pearson_r": round(pr, 4),
            "binary_ge4_kappa": round(kap, 4),
            "human_mean": round(float(hv.mean()), 2),
            "judge_mean": round(float(jv.mean()), 2),
        }

    calibration_audit = {
        "all_50_gemini_rated": {
            "n_total": len(manual_rows),
            "n_refusals": len(manual_rows) - len(non_ref_rows),
            "n_unanswerable": sum(r["question_type"] == "unanswerable" for r in manual_rows),
            "raw_judge_correctness": _corr_and_agree(
                manual_rows, "judge_correctness", "human_correctness"
            ),
            "faithfulness": _corr_and_agree(
                manual_rows, "judge_faithfulness", "human_faithfulness"
            ),
        },
        "non_refusal_subset_n33": {
            "raw_judge_correctness": _corr_and_agree(
                non_ref_rows, "judge_correctness", "human_correctness"
            ),
            "faithfulness": _corr_and_agree(
                non_ref_rows, "judge_faithfulness", "human_faithfulness"
            ),
        },
        "answerable_non_refusal_n33": len(ans_non_ref_rows),
        "qwen_human_rated_count": 0,
        "exact_binomial_intervals": {
            "peer_iaa_validity_49_of_50": {
                "wilson_95_ci": [round(x, 4) for x in wilson_score_ci(49, 50)],
                "clopper_pearson_95_ci": [round(x, 4) for x in clopper_pearson_ci(49, 50)],
            },
            "peer_iaa_answerability_50_of_50": {
                "chance_agreement_pe_at_45_5_split": round((0.9**2) + (0.1**2), 4),
                "clopper_pearson_95_ci": [round(x, 4) for x in clopper_pearson_ci(50, 50)],
            },
            "unanswerable_unique_items_24_of_24": {
                "clopper_pearson_95_ci": [round(x, 4) for x in clopper_pearson_ci(24, 24)],
                "wilson_95_ci": [round(x, 4) for x in wilson_score_ci(24, 24)],
            },
            "unanswerable_all_scripts_72_of_72": {
                "clopper_pearson_95_ci": [round(x, 4) for x in clopper_pearson_ci(72, 72)],
            },
        },
    }

    # 5. Parallel Leakage Non-Parallel Split & Bilingual Equivalence (Issue 4)
    mp_qids = [
        it["qid"]
        for it in test_ans
        if any(c.startswith("nrb_mp_2082_83_ne_") for c in it["gold_chunk_ids"])
    ]
    non_mp_qids = [q for q in test_ans_qids if q not in set(mp_qids)]
    leak_json = json.loads((res_dir / "leakage_ablation_test.json").read_text(encoding="utf-8"))
    leakage_refined = {
        "n_parallel_mp_queries": len(mp_qids),
        "n_non_parallel_queries": len(non_mp_qids),
        "non_parallel_pct": round(len(non_mp_qids) / len(test_ans_qids) * 100.0, 2),
        "non_mp_subset_from_leakage_log": {
            sys_k: {
                "ne_only_ndcg10": round(
                    leak_json["systems"][sys_k]["subsets"]["non_mp_queries"]["strict_nepali_gold"][
                        "ne_only"
                    ]["ndcg@10"]["mean"],
                    4,
                ),
                "all_langs_ndcg10": round(
                    leak_json["systems"][sys_k]["subsets"]["non_mp_queries"]["strict_nepali_gold"][
                        "all_langs"
                    ]["ndcg@10"]["mean"],
                    4,
                ),
                "delta": round(
                    leak_json["systems"][sys_k]["subsets"]["non_mp_queries"]["strict_nepali_gold"][
                        "paired_test_all_vs_ne"
                    ]["ndcg@10"]["delta"],
                    4,
                ),
                "en_hijack_top5_pct": round(
                    leak_json["systems"][sys_k]["subsets"]["non_mp_queries"][
                        "english_chunk_hijack_under_all_langs"
                    ]["en_in_top5_rate"]["mean"]
                    * 100.0,
                    1,
                ),
            }
            for sys_k in ("bm25", "multilingual-e5-large", "bge-m3")
        },
        "parallel_mp_9_queries_doc_equivalent": {
            sys_k: leak_json["systems"][sys_k]["subsets"]["parallel_mp_queries"].get(
                "parallel_equivalent_doc_level", {}
            )
            for sys_k in ("bm25", "multilingual-e5-large", "bge-m3")
        },
    }

    # 6. Per-Question-Type, Authority, and Difficulty Retrieval Breakdowns (Issue 7, Q3)
    fine_grained_breakdowns: dict[str, Any] = {}
    for group_field in ("question_type", "source_authority", "difficulty"):
        buckets: dict[str, list[str]] = {}
        for it in test_ans:
            buckets.setdefault(str(it[group_field]), []).append(it["qid"])
        fg_entry: dict[str, Any] = {}
        for b_key, qlist in sorted(buckets.items()):
            fg_entry[b_key] = {
                "n": len(qlist),
                "dev_bm25_ndcg10": round(
                    float(
                        extract_per_query_vector(
                            bm25_test["scripts"]["devanagari"]["metrics"]["per_query"],
                            "ndcg@10",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
                "dev_rerank_ndcg10": round(
                    float(
                        extract_per_query_vector(
                            rerank_test["scripts"]["devanagari"]["metrics"]["per_query"],
                            "ndcg@10",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
                "rom_raw_bge_ndcg10": round(
                    float(
                        extract_per_query_vector(
                            bge_test["scripts"]["romanized"]["metrics"]["per_query"],
                            "ndcg@10",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
                "rom_norm_rerank_ndcg10": round(
                    float(
                        extract_per_query_vector(
                            norm_rerank_test["stages"]["hybrid_rrf_rerank"]["metrics"]["per_query"],
                            "ndcg@10",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
                "en_naive_rrf_r5": round(
                    float(
                        extract_per_query_vector(
                            naive_test["scripts"]["english"]["metrics"]["per_query"],
                            "recall@5",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
                "en_aware_bge_r5": round(
                    float(
                        extract_per_query_vector(
                            aware_test["scripts"]["english"]["metrics"]["per_query"],
                            "recall@5",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
                "en_rerank_ndcg10": round(
                    float(
                        extract_per_query_vector(
                            rerank_test["scripts"]["english"]["metrics"]["per_query"],
                            "ndcg@10",
                            qids=qlist,
                        )[1].mean()
                    ),
                    3,
                ),
            }
        fine_grained_breakdowns[group_field] = fg_entry

    # 7. PDF ToUnicode CMap Byte Audit & XLM-R Subword Token Truncation Audit (M8)
    cmap_byte_audit = audit_pdf_cmap(
        ROOT / "data/raw_pdfs/nrb_mp_2083_84_ne.pdf",
        ROOT / "data/processed/extracted/nrb_mp_2083_84_ne.jsonl",
    )
    xlmr_truncation_audit = audit_xlmr_subword_truncation(
        chunks_all, test_ans, bge_test, me5_test
    )

    # Check shared acceptable chunks between dev and test
    dev_gold = {c for it in dev_ans for c in it["gold_chunk_ids"]}
    test_gold = {c for it in test_ans for c in it["gold_chunk_ids"]}
    dev_acc = {c for it in dev_ans for c in it["acceptable_chunk_ids"]}
    test_acc = {c for it in test_ans for c in it["acceptable_chunk_ids"]}
    shared_any = (dev_gold | dev_acc) & (test_gold | test_acc)

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_disjointness_audit": {
            "shared_gold_chunks": len(dev_gold & test_gold),
            "shared_gold_or_acceptable_chunks": sorted(shared_any),
        },
        "fusion_and_lexical_baselines": fusion_baselines_test,
        "cluster_bootstrap_and_holm_bonferroni": cluster_tests_raw,
        "provenance_and_codemix_audit": provenance_and_codemix_audit,
        "judge_and_iaa_calibration_audit": calibration_audit,
        "parallel_leakage_non_mp_breakdown": leakage_refined,
        "fine_grained_breakdowns": fine_grained_breakdowns,
        "pdf_tounicode_byte_audit": cmap_byte_audit,
        "xlmr_subword_truncation_audit": xlmr_truncation_audit,
    }

    out_path = res_dir / "peer_review_revisions.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved peer-review revision audit -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
