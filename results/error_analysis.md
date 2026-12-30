# Day 21B: Deep Error Analysis & Failure Taxonomy

> **Scope:** Frozen `data/eval/test.jsonl` (`230` queries × `3` scripts = `690` query-script pairs: `618` answerable, `72` unanswerable).
> **Systems Audited:**
> - **Retrieval:** `BGE-M3` Dense, Naive Hybrid RRF, Script-Aware Hybrid RRF, `bge-reranker-v2-m3`, and LLM-Normalized Romanized (`qwen/qwen3.8-27b` + Hybrid RRF + `bge-reranker-v2-m3`).
> - **End-to-End Generation (both cross-family judged):** `best_script_aware + gemini-3.5-flash-lite` (`690/690`) and `best_script_aware + groq qwen/qwen3.8-27b` (`690/690`).
> **Reproducibility:** All counts and examples below are programmatically extracted by [`scripts/analyze_errors.py`](../scripts/analyze_errors.py) and saved in [`results/error_analysis_summary.json`](error_analysis_summary.json).

---

## 1. End-to-End RAG Failure Taxonomy (618 Answerable + 72 Unanswerable Queries)

Across all `690` frozen test queries, **both** generators achieve **100.0% (`72/72`) Unanswerable Refusal Accuracy** (zero hallucinations on out-of-scope questions). On the `618` answerable queries, every non-success case falls into one of six mutually exclusive primary failure categories:

| Primary Failure Category | Gemini 3.5 Flash Lite (`n=618`) | Qwen 3.8 27B (`n=618`) | Root Stage |
|---|---:|---:|---|
| **Success** (gold in Top-5, verified gold citation, no hallucinated citation, Judge C ≥ 3 & F ≥ 3) | **527 (85.3%)** | **519 (84.0%)** | — |
| 1. **Retrieval Miss** (no gold/acceptable chunk in Top-5) | 61 (9.9%) | 61 (9.9%) | Retrieval |
| 2. **Multi-Clause Partial-Evidence Refusal** (only 1 of 2+ gold clauses in Top-5 → grounded refusal) | 12 (1.9%) | 12 (1.9%) | Retrieval (Multi-Hop) |
| 3. **Wrong Citation Despite Gold in Context** (cited a non-gold Top-5 chunk) | 9 (1.5%) | 17 (2.8%) | Generation / Attribution |
| 4. **Hallucinated Citation** (cited a `chunk_id` absent from Top-5 context) | 7 (1.1%) | 2 (0.3%) | Generation (ID Splice) |
| 5. **Wrong / Incomplete Answer** (gold cited, Judge Correctness ≤ 2) | 2 (0.3%) | 6 (1.0%) | Generation / Reasoning |
| 6. **False Refusal Despite Full Gold** (all gold clauses present, yet refused) | 0 (0.0%) | 1 (0.2%) | Generation (Flag Mismatch) |
| **Total Non-Success Cases** | **91 (14.7%)** | **99 (16.0%)** | |

**Headline Takeaway:** **80.2% of Gemini's failures (`73/91`) and 73.7% of Qwen's failures (`73/99`) originate in retrieval** (`61` total Top-5 misses + `12` incomplete multi-clause Top-5 sets), *not* generation hallucination.

---

## 2. Mystery #1 Solved: Why `multi_clause` Had a 27.5% False-Refusal Rate Despite 96.1% Context Gold Hit

**The Apparent Paradox:** On the `51` `multi_clause` queries (`17` items × `3` scripts), **both** Gemini 3.5 Flash Lite and Qwen 3.8 27B recorded **`96.1%` (`49/51`) Context Gold Hit** yet **`27.5%` (`14/51`) false refusals**—suggesting at first glance that LLMs were over-refusing answerable synthesis questions.

**The Verified Root Cause (`HitAny@5` vs. `AllGold@5`):**
`context_gold_hit_rate` measures **`HitAny@5`** (whether *at least one* gold chunk appears in Top-5). Multi-clause queries require synthesizing **2+ separate clauses** (`AllGold@5`):

| Multi-Clause Context Completeness (`n=51`) | Count (% of 51) | Gemini Refusals | Qwen Refusals |
|---|---:|---:|---:|
| **All Gold Clauses in Top-5 (`AllGold@5`)** | 27 (52.9%) | **0 / 27 (0.0%)** | **0 / 27 (0.0%)** |
| **Partial Gold Only (1 of 2+ clauses missing)** | 22 (43.1%) | **12 / 22 (54.5%)** | **12 / 22 (54.5%)** |
| **No Gold Clauses in Top-5** | 2 (3.9%) | **2 / 2 (100.0%)** | **2 / 2 (100.0%)** |
| **Total** | **51 (100%)** | **14 / 51 (27.5%)** | **14 / 51 (27.5%)** |

- **Zero true over-refusals:** When *all* required clauses were actually present in Top-5 (`27/51`), **neither Gemini nor Qwen ever refused (`0/27`)**.
- **Cross-family consensus:** **13 of the 14** refused `(qid, script)` pairs are **identical** across Gemini and Qwen (only 1 disagreement each: `q_0317` Romanized refused by Gemini only; `q_0315` English refused by Qwen only).
- **Reframing for the paper:** The `27.5%` multi-clause "false-refusal" rate is actually **desirable grounded refusal behavior** caused by a **multi-hop Top-5 retrieval completeness bottleneck** (`HitAny@5 = 96.1%` masking `AllGold@5 = 52.9%`).

**Concrete Examples:**
- **`q_0317` (Devanagari, Gemini & Qwen both refused):** Asks for *both* (a) listing suspension conditions (`nepse_listing_trading_reg_2075_ne_c004`, retrieved) and (b) broker settlement failure penalty (`nepse_listing_trading_reg_2075_ne_c012`, **missing** from Top-5). Both models refused rather than fabricating the missing penalty.
- **`q_0324` (Devanagari & Romanized, both refused):** Asks for *both* minimum infrastructure timeline (`sebon_broker_dealer_reg_2064_ne_c005`, retrieved) and Schedule-11 annual income slabs (`sebon_broker_dealer_reg_2064_ne_c032`, **missing** from Top-5).
- **`q_0316` (Romanized, both refused):** Neither `nepse_clearing_settlement_bylaws_2069_ne_c011` nor `c014` appeared in Top-5 (`NoGold`).

---

## 3. Mystery #2 Solved: What Drives the `-0.116` nDCG@10 Residual Gap (Normalized Romanized `0.791` vs. Native Devanagari `0.907`)

Across all `206` answerable `test.jsonl` queries on `bge-reranker-v2-m3`:
- **Tied:** `155 / 206` (`75.2%`) — including `6` queries where both scored `0.0`.
- **Normalized Romanized > Native Devanagari:** `6 / 206` (`2.9%`).
- **Native Devanagari > Normalized Romanized:** **`45 / 206` (`21.8%`)**, accounting for `-25.03` cumulative nDCG@10 loss (net mean gap **`-0.1164`**).

**Exact Pipeline Attribution of the 45 Losses:**
- **Stage-1 Top-25 Candidate Miss (`13` queries):** Contributes **`-12.50` (`49.9%` of total loss)** — normalization altered key regulatory terms so the gold chunk fell completely outside the Top-25 Hybrid RRF pool.
- **Cross-Encoder Reranker Rank Drop (`32` queries):** Contributes **`-12.53` (`50.1%` of total loss)** — the gold chunk reached Top-25, but lexical/terminological mismatch caused `bge-reranker-v2-m3` to rank it lower than native Devanagari.

**Four Recurring Linguistic Failure Modes (with Real Examples):**
1. **Prompt-Glossary Over-Substitution / Concept Conflation (`q_0082`, `1.0 → 0.0`):**
   - *Romanized:* `"margin trading facility ko adhiktam percent kati ho?"`
   - *Normalized:* `"शेयर धितो कर्जा सुविधाको अधिकतम प्रतिशत कति हो?"` (mapped SEBON *margin trading* to NRB *share-backed loan / margin lending* because of the prompt glossary)
   - *Native Devanagari:* `"मार्जिन ट्रेडिङ सुविधा को अधिकतम प्रतिशत कति छ?"`
2. **Literal Translation & Hindi Lexical Interference (`q_0050`, `q_0063`, `1.0 → 0.0`):**
   - *Romanized (`q_0050`):* `"CDS ko karmachari, deposit member ra issuer le beneficiary sanga sambandhit detail kahile legal authority lai dinu parcha..."`
   - *Normalized:* `"सीडीएसका कर्मचारी, जम्मा सदस्य र जारीकर्ताले लाभार्थीसँग सम्बन्धित विवरण कब कानुनी अधिकारीलाई दिनुपर्छ..."` (used Hindi **`कब`** instead of Nepali `कहिले`, and literal `जम्मा सदस्य` / `जारीकर्ता` / `लाभार्थी` instead of statutory `निक्षेप सदस्य` / `निष्काशनकर्ता` / `हितग्राही`).
3. **Semantic Distortion of Uncommon Legal Terms (`q_0116`, `1.0 → 0.0`):**
   - *Romanized:* `"SEBON mutual fund regulation ma ... suricharan kharaji ka lagi dhito patra bazar ma nivedan dinu parcha?"`
   - *Normalized:* `"नेपाल धितोपत्र बोर्डको समन्वित निधि नियमनमा ... सूचना प्रकाशित गरी धितोपत्र बजारमा निवेश गर्नुपर्छ?"` (turned *mutual fund* into `समन्वित निधि` instead of `सामूहिक लगानी कोष`, and *delisting application* into *publish notice and invest*).
4. **Interrogative & Orthographic Drift (`q_0007`, `q_0113`, `1.0 → 0.0`):**
   - `q_0007`: `"kasto kasto company"` → `"कुनै कुनै कम्पनी"` ("some/any" instead of `"कुन-कुन अवस्थाका"`).
   - `q_0113`: `"Poush"` / `"benchmark"` → `"पौष"` / `"बेन्चमार्क"` vs. statutory `"पुस"` / `"बेञ्चमार्क"`.

---

## 4. Mystery #3 Solved: Concrete Anatomy of English Naive RRF Collapse (`66.3% → 27.4%` R@5)

On English queries (`n=206`), fusing BM25 + `BGE-M3` with Naive RRF drops `Recall@5` by **`-38.8` points (`66.3% → 27.4%`)**, causing **`86` individual English queries** to lose their gold chunk from Top-5.

**Why Stray ASCII Tokens Destroy Naive RRF:**
Even though the corpus is `100%` Nepali (`languages=("ne",)`), a handful of long NRB Unified Directive chunks (`nrb_ud_abc_2082_ne_c308`–`c584`) contain embedded English tables, footnotes, and statutory headers. When an English query hits BM25, **English stopwords and generic banking terms** match *only* those few bilingual Nepali chunks—assigning them top BM25 ranks (`1–10`) that outvote `BGE-M3`'s Rank-1 semantic match in RRF!

- **Top Culprit Stray ASCII Tokens across the 86 Collapsed Queries:** `the` (`237` matches), `to` (`145`), `and` (`135`), `of` (`111`), `for` (`108`), `a` (`106`), `in` (`92`), `under` (`92`), `is` (`67`), `nrb` (`60`), `be` (`58`), `securities` (`45`).

**Concrete Examples (Dense Rank-1 Destroyed by Naive RRF):**
- **`q_0011` (`nrb_mp_2082_83_midterm_ne_c002`):** `BGE-M3` retrieved the exact gold chunk at **Rank 1**. Naive RRF replaced Top-3 with unrelated `nrb_ud_abc_2082_ne` chunks (`c341`, `c402`, `c417`) solely because they matched English words (`the`, `to`, `and`, `in`, `is`, `by`, `on`, `policy`, `review`).
- **`q_0023` (`nrb_ud_psd_2082_ne_c055`):** `BGE-M3` retrieved the exact gold chunk at **Rank 1**. Naive RRF pushed it out of Top-5 in favor of `nrb_ud_abc_2082_ne_c312` (`bm25_rank=6`, `dense_rank=4`) and `c496` (`bm25_rank=3`, `dense_rank=45`).
- **`q_0002` (`nepse_trading_bylaws_2075_ne_c005`):** Naive RRF filled Top-3 with `nrb_ud_abc_2082_ne` (`c316`, `c322`, `c315`) via `a`, `buy`, `in`, `must`, `or`, `securities`, `the`, `trading`, `under`.

---

## 5. Generation-Only Failure Patterns (50+ Stratified Cases Inspected Across Both Models)

Beyond retrieval misses (`61`) and partial-evidence multi-clause refusals (`12`), genuine generation errors are rare (`18/618 = 2.9%` on Gemini; `26/618 = 4.2%` on Qwen) and fall into three clean patterns:

1. **Chunk-ID Prefix/Suffix Splicing (Hallucinated Citations — `7` Gemini, `2` Qwen):**
   - Neither model invents random IDs; instead, both **splice** the document prefix of one retrieved chunk with the chunk number of another retrieved chunk!
   - *Gemini `q_0027` (Devanagari):* Context contained `nrb_mp_2082_83_annual_ne_c014` and `nrb_mp_2082_83_ne_c006` → Gemini cited `[nrb_mp_2082_83_ne_c014]` (Judge Faithfulness=5, Correctness=4, answer text was accurate).
   - *Qwen `q_0256` (English):* Context contained `nrb_mp_2083_84_q1_ne_c008` and `nrb_mp_2083_84_ne_c007` → Qwen cited `[nrb_mp_2083_84_q1_ne_c007]`.
2. **Wrong Citation Despite Gold in Context (`9` Gemini, `17` Qwen):**
   - Splits into two sub-types:
     - *Benign neighboring/parallel clause citation* (Judge F=5, C=5): e.g., Gemini `q_0134` cited `sebon_public_issue_dir_2073_ne_c003` instead of `c012`; Qwen `q_0041` cited `nepse_listing_bylaws_2075_ne_c008` instead of `nepse_listing_trading_reg_2075_ne_c004` while still giving a 5/5 answer.
     - *Misread distractor chunk* (Judge F=2, C=2): e.g., Qwen `q_0027` cited `nrb_mp_2082_83_ne_c024` instead of `c006` and reported `25%` instead of `20%`.
3. **Numerical Extraction / Completeness Errors (`2` Gemini, `6` Qwen):**
   - E.g., Qwen `q_0048` (Romanized) cited the exact gold chunk `sebon_merchant_banker_reg_2064_ne_c016` but extracted `30 days` instead of `60 days` (Judge F=2, C=2); Gemini `q_0008` (English) missed the `5x net worth` cap from `sebon_margin_trading_dir_2082_ne_c004`.
   - Qwen also had **1** JSON flag mismatch (`q_0082` Devanagari): it wrote the completely correct 5/5 answer with gold citation `c005`, yet accidentally set `is_refusal=true` in the JSON output.

---

## 6. Actionable Engineering Takeaways (Directly Informing Phase 4 & Future Work)
1. **Multi-clause retrieval:** Increase generator context from Top-5 to Top-8 (or add query decomposition) for multi-clause questions to close the `AllGold@5` (`52.9%`) bottleneck.
2. **Query normalization:** Remove over-broad glossary mappings (like `margin lending → शेयर धितो कर्जा`) that collide with distinct SEBON terms (`margin trading`), and add a Nepali-only statutory terminology constraint to eliminate Hindi interference (`कब`, `निवेश`).
3. **Citation post-validation:** Enforce a deterministic regex/set guard (or structured enum constrained to the 5 retrieved `chunk_id`s) to eliminate 100% of chunk-ID splice hallucinations (`7` Gemini, `2` Qwen → `0`).
