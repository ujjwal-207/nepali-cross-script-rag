# Benchmarking Cross-Script Hybrid Retrieval-Augmented Generation for Nepali Financial Regulations

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Dataset: CC BY 4.0](https://img.shields.io/badge/Benchmark-CC%20BY%204.0-green.svg)](LICENSE)

Official code, **NEPSE-CrossScript-289** triscriptal benchmark, PDF encoding forensics toolkit, reproducible evaluation suite, and FastAPI/Next.js Glass-Box inspector for:

> **Benchmarking Cross-Script Hybrid Retrieval-Augmented Generation for Nepali Financial Regulations**  
> Ujjwal Nepal (2026) — [Compiled Manuscript (`paper/main.pdf`)](paper/main.pdf)

---

## Overview

Users querying Nepali financial and capital-market regulations (NRB Monetary Policy & Unified Directives, SEBON Acts/Regulations, NEPSE/CDSC Bylaws) write across three scripts:
- **Native Devanagari Nepali:** `शेयर धितो कर्जाको अधिकतम सीमा कति छ?`
- **Code-Mixed Romanized Nepali:** `share dhito karja ko adhiktam limit kati chha?`
- **Cross-Lingual English:** `What is the maximum margin lending limit against shares?`

This repository provides:
1. **PDF Encoding Forensics & Span-Level Ingestion (`src/ingestion/`):** Mixed-span legacy TrueType conversion (`Preeti`, `FontasyHimali`, `Kantipur`, `PCS NEPALI`), a Devanagari `ToUnicode` CMap structural-invariant detector (`cmap_detector.py`), and structure-aware legal chunking across 23 official PDFs (1,068 pages; 1,394 chunks; 1,336 Nepali primary index).
2. **NEPSE-CrossScript-289 Benchmark (`data/eval/`):** 289 parallel triscriptal QA items (867 queries + 82 controlled Romanized orthographic perturbations across 41 answerable test items, forming $41 \times 3 = 123$ spelling realizations), Union-Find gold-chunk-disjoint `dev` (59) / frozen `test` (230) splits, and a 50-item blind external native-speaker audit ($\kappa = 1.00$ answerability, 98.0% item validity).
3. **Cross-Script Retrieval, Script-Aware RRF & Ablations (`src/retrieval/`, `scripts/`):** BM25, `mE5-large`, `BGE-M3`, Naive vs. Script-Aware RRF, dev-tuned Weighted/Convex fusion, `bge-reranker-v2-m3`, rule-based phonetic transliteration, contextual LLM query normalization, and 10,000-resample paired & cluster-bootstrap significance tests.
4. **Citation-Grounded RAG & Glass-Box Web Inspector (`src/generation/`, `api/`, `web/`):** Clause-level citation verification, adversarial unanswerable abstention, FastAPI streaming backend, and Next.js inspection UI.

---

## Headline Frozen-Test Results (`n = 206` answerable, `n = 24` unanswerable)

### Retrieval (`nDCG@10` / `Recall@5` on 1,336 Nepali chunks)

| Retriever | Devanagari | Romanized | English |
| :--- | :---: | :---: | :---: |
| Okapi BM25 | 0.786 / 87.1% | 0.113 / 14.3% | 0.040 / 4.4% |
| `mE5-large` (Dense) | 0.683 / 79.4% | 0.175 / 22.8% | 0.425 / 53.9% |
| `BGE-M3` (Dense) | 0.716 / 81.1% | 0.170 / 23.5% | 0.563 / 66.3% |
| Naive RRF (`BM25 + BGE-M3`) | 0.754 / 85.0% | 0.132 / 18.4% | **0.219 / 27.4%** |
| Script-Aware RRF (`BM25 + BGE-M3`) | 0.754 / 85.0% | 0.170 / 23.5% | 0.563 / 66.3% |
| Script-Aware RRF + `bge-reranker-v2-m3` | **0.907 / 95.6%** | 0.255 / 30.3% | **0.726 / 84.0%** |
| Rule-Based Phonetic Translit. + BM25 | — | 0.273 / 36.2% | — |
| `Qwen3.8-27B` Norm + Hybrid + Reranker | — | **0.791 / 86.9%** | — |

### End-to-End Grounded RAG (`690` test queries per system)

| System | Overall Citation F1 | Unanswerable Refusal Acc. | Hallucinated Citation Rate |
| :--- | :---: | :---: | :---: |
| BM25 + `Gemini 3.5 Flash-Lite` (lexical lower bound) | 32.5% | 98.6% (71/72 runs) | 1.16% |
| Best Script-Aware + `Gemini 3.5 Flash-Lite` | 81.4% | **100.0%** (24/24 items; 95% CI [85.8%, 100.0%]) | 1.30% |
| Best Script-Aware + `Qwen3.8-27B` | **81.9%** | **100.0%** (24/24 items; 95% CI [85.8%, 100.0%]) | **0.29%** |

---

## Repository Structure

```text
nepali-cross-script-rag/
├── src/
│   ├── ingestion/       # Span-level Preeti extractor, CMap forensics detector, legal chunker
│   ├── retrieval/       # BM25, BGE-M3/mE5 FAISS dense, Script-Aware RRF, reranker, normalizer
│   ├── generation/      # Citation-grounded RAG pipeline & strict JSON prompts
│   └── evaluation/      # Retrieval/generation metrics, cluster bootstrap, IAA, ablation metrics
├── api/                 # FastAPI backend (SSE streaming & Glass-Box telemetry)
├── web/                 # Next.js / React Glass-Box inspector UI
├── data/
│   ├── manifest.csv     # SHA-256 manifest of all 23 official regulatory PDFs
│   ├── processed/       # Clean Unicode JSONL chunks & corpus inspection reports
│   └── eval/            # NEPSE-CrossScript-289 (dev.jsonl, test.jsonl, split_manifest, peer_iaa/)
├── results/             # Frozen retrieval, ablation, significance, and RAG generation logs
├── scripts/             # Audit, benchmark, ablation, plotting, and paper-verification CLIs
├── notebooks/           # GPU notebooks (T4 embeddings, reranking, ablations)
├── paper/               # Modular LaTeX source, auto-generated tables/figures, compiled PDFs
└── tests/               # Unit and artifact consistency tests (125 tests)
```

---

## Quick Start & Reproducibility

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ingestion,retrieval,api,paper]"
cp .env.example .env
```

### 2. Run Unit Tests & Verify All Paper Numbers
All figures, tables, LaTeX references, double-blind checks, and headline numbers can be verified offline directly from `data/` and `results/`:
```bash
pytest -q
python scripts/verify_paper_numbers.py
```

### 3. Regenerate Figures, Tables & Manuscript PDFs
```bash
python scripts/run_peer_review_revisions.py
MPLCONFIGDIR=/tmp/mpl python scripts/make_plots.py
./paper/build.sh
```

### 4. Run the Glass-Box RAG Web Inspector
```bash
# Terminal 1: FastAPI backend (port 9000)
uvicorn api.main:app --host 0.0.0.0 --port 9000

# Terminal 2: Next.js frontend
cd web && npm install && npm run dev
```

### 5. Audit New Nepali Regulatory PDFs for Legacy Fonts & CMap Collisions
```bash
python scripts/audit_pdfs.py path/to/pdfs/
```

---

## Citation

```bibtex
@misc{nepal2026crossscriptrag,
  title={Benchmarking Cross-Script Hybrid Retrieval-Augmented Generation for Nepali Financial Regulations},
  author={Nepal, Ujjwal},
  year={2026},
  url={https://github.com/ujjwal-207/nepali-cross-script-rag}
}
```

## Licensing

See [LICENSE](LICENSE) for full details:
- **Software & Source Code:** MIT License.
- **Benchmark Annotations (`NEPSE-CrossScript-289` in `data/eval/`):** Creative Commons Attribution 4.0 International (`CC BY 4.0`).
- **Official Nepali Statutory & Regulatory Texts (`data/processed/`):** Official acts, regulations, bylaws, and directives promulgated by NRB, SEBON, and NEPSE/CDSC, which carry no copyright protection pursuant to Section 7 of the Copyright Act, 2059 (2002) of Nepal.
