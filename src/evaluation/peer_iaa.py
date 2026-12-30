"""Peer Inter-Annotator Agreement (IAA) Toolkit for NEPSE Cross-Script Eval.

Provides:
  1. Stratified 50-item blind sampling from ``data/eval/nepse_cross_script_eval.jsonl``
     across ``question_type`` (including ``unanswerable`` items paired with top-1
     BM25 candidate passages so ``is_answerable`` is genuinely blind).
  2. Export to both:
     - Google-Sheets-ready CSV (``peer_iaa_50_blind.csv``)
     - Standalone single-file HTML review app (``peer_iaa_50_review.html``)
  3. Validation against ``data/eval/schema.json`` ``peer_verifications`` format.
  4. Exact code-computed **Cohen's kappa** (binary & multi-class) and
     **Fleiss' kappa** across >=2 raters, plus raw percent agreement and
     confusion matrices.
"""

from __future__ import annotations

import csv
import html
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

VALID_VERDICTS = ("valid", "needs_revision", "invalid")
ANNOTATOR_ID_RE = re.compile(r"^[a-z0-9_-]{2,32}$")


def cohens_kappa(
    rater_a: Sequence[Any],
    rater_b: Sequence[Any],
    *,
    labels: Sequence[Any] | None = None,
) -> float:
    """Compute unweighted Cohen's kappa between two aligned rater sequences.

    Returns 1.0 if both raters agree on 100% of items and expected agreement
    ``p_e == 1.0`` (degenerate constant-label case), or standard
    ``(p_o - p_e) / (1 - p_e)`` otherwise.
    """
    if len(rater_a) != len(rater_b) or len(rater_a) == 0:
        raise ValueError("rater_a and rater_b must be non-empty sequences of equal length.")

    n = len(rater_a)
    cats = list(labels) if labels is not None else sorted(set(rater_a) | set(rater_b), key=str)
    p_o = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n

    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    p_e = sum((counts_a[c] / n) * (counts_b[c] / n) for c in cats)

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def fleiss_kappa(
    ratings_matrix: Sequence[Sequence[Any]],
    *,
    labels: Sequence[Any] | None = None,
) -> float:
    """Compute Fleiss' kappa for N items rated by k >= 2 raters each.

    Args:
        ratings_matrix: Sequence of N items, where each item is a sequence of k
            labels (one per rater, same k for all items).
        labels: Optional explicit category list.
    """
    n_items = len(ratings_matrix)
    if n_items == 0:
        raise ValueError("ratings_matrix must be non-empty.")
    k = len(ratings_matrix[0])
    if k < 2:
        raise ValueError(f"Fleiss' kappa requires k >= 2 raters, got {k}.")
    if any(len(row) != k for row in ratings_matrix):
        raise ValueError("All items in ratings_matrix must have the same number of raters.")

    cats = (
        list(labels)
        if labels is not None
        else sorted({val for row in ratings_matrix for val in row}, key=str)
    )
    total_ratings = n_items * k

    # Proportion of all assignments in each category
    cat_totals = Counter(val for row in ratings_matrix for val in row)
    p_e = sum((cat_totals[c] / total_ratings) ** 2 for c in cats)

    # Per-item agreement P_i
    p_i_sum = 0.0
    for row in ratings_matrix:
        rc = Counter(row)
        p_i_sum += (sum(cnt * (cnt - 1) for cnt in rc.values())) / (k * (k - 1))
    p_bar = p_i_sum / n_items

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def sample_peer_iaa_subset(
    eval_items: Sequence[Mapping[str, Any]],
    *,
    n_items: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample a stratified subset by question_type, shuffled blindly."""
    if n_items <= 0 or n_items > len(eval_items):
        raise ValueError(f"n_items must be in [1, {len(eval_items)}], got {n_items}.")

    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in eval_items:
        by_type[str(item.get("question_type", "unknown"))].append(dict(item))

    # Proportional allocation with largest-remainder rounding
    total = len(eval_items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for qt in sorted(by_type.keys()):
        exact = n_items * len(by_type[qt]) / total
        floor_q = min(len(by_type[qt]), int(exact))
        quotas[qt] = floor_q
        remainders.append((exact - floor_q, qt))

    remaining = n_items - sum(quotas.values())
    remainders.sort(key=lambda t: (-t[0], t[1]))
    for _, qt in remainders:
        if remaining <= 0:
            break
        if quotas[qt] < len(by_type[qt]):
            quotas[qt] += 1
            remaining -= 1

    sampled: list[dict[str, Any]] = []
    for qt in sorted(by_type.keys()):
        pool = list(by_type[qt])
        pool.sort(key=lambda x: x["qid"])
        rng.shuffle(pool)
        sampled.extend(pool[: quotas[qt]])

    rng.shuffle(sampled)
    return sampled


def validate_peer_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single peer verification record against schema.json."""
    annotator_id = str(record.get("annotator_id", "")).strip().lower()
    if not ANNOTATOR_ID_RE.match(annotator_id):
        raise ValueError(
            f"Invalid annotator_id={annotator_id!r}. Must match ^[a-z0-9_-]{{2,32}}$."
        )

    verdict = str(record.get("verdict", "")).strip().lower()
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict={verdict!r}. Must be one of {VALID_VERDICTS}.")

    raw_ans = record.get("is_answerable")
    if isinstance(raw_ans, bool):
        is_answerable = raw_ans
    elif isinstance(raw_ans, str):
        low = raw_ans.strip().lower()
        if low in {"true", "yes", "1", "answerable"}:
            is_answerable = True
        elif low in {"false", "no", "0", "unanswerable"}:
            is_answerable = False
        else:
            raise ValueError(f"Invalid is_answerable string: {raw_ans!r}")
    else:
        raise ValueError(f"Invalid is_answerable value: {raw_ans!r}")

    notes = str(record.get("notes", "") or "").strip()[:300]
    return {
        "annotator_id": annotator_id,
        "verdict": verdict,
        "is_answerable": is_answerable,
        "notes": notes,
    }


def export_blind_csv(
    blind_items: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Write a Google-Sheets / Excel-ready blind review CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "item_no",
        "qid",
        "source_authority",
        "query_devanagari",
        "query_romanized",
        "query_english",
        "evidence_passages",
        "proposed_answer_en",
        "proposed_answer_ne",
        "annotator_id",
        "verdict",
        "is_answerable",
        "notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(blind_items, start=1):
            passages_text = "\n\n---\n\n".join(
                f"[{p['chunk_id']} | {p['doc_id']} | p.{p['page']}]\n{p['text']}"
                for p in item["evidence_passages"]
            )
            writer.writerow(
                {
                    "item_no": idx,
                    "qid": item["qid"],
                    "source_authority": item["source_authority"],
                    "query_devanagari": item["query_devanagari"],
                    "query_romanized": item["query_romanized"],
                    "query_english": item["query_english"],
                    "evidence_passages": passages_text,
                    "proposed_answer_en": item["proposed_answer_en"],
                    "proposed_answer_ne": item["proposed_answer_ne"],
                    "annotator_id": "",
                    "verdict": "",
                    "is_answerable": "",
                    "notes": "",
                }
            )
    return output_path


def export_standalone_html(
    blind_items: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Write a zero-dependency standalone single-file HTML Peer IAA review app."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items_json = json.dumps(list(blind_items), ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NEPSE Cross-Script Eval — Blind Peer IAA Review ({len(blind_items)} Items)</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
  header {{ position: sticky; top: 0; z-index: 10; background: #0b1220; border-bottom: 1px solid var(--border); padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  .title {{ font-weight: 700; font-size: 16px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  input[type="text"], textarea {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 14px; }}
  button {{ border: 1px solid var(--border); background: #1e293b; color: var(--text); padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  button:hover {{ border-color: var(--accent); }}
  button.primary {{ background: #0284c7; border-color: #0284c7; }}
  button.primary:hover {{ background: #0369a1; }}
  main {{ max-width: 980px; margin: 20px auto; padding: 0 16px 60px; }}
  .progress-wrap {{ background: #1e293b; border-radius: 999px; height: 8px; overflow: hidden; margin-bottom: 16px; }}
  .progress-bar {{ height: 100%; background: var(--green); width: 0%; transition: width 0.2s; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 16px; }}
  .meta {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 13px; margin-bottom: 10px; }}
  .q-block {{ background: #0f172a; border-left: 3px solid var(--accent); padding: 10px 14px; border-radius: 6px; margin-bottom: 10px; }}
  .q-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .passage {{ background: #0b1220; border: 1px solid var(--border); border-radius: 6px; padding: 12px; margin-bottom: 10px; white-space: pre-wrap; font-size: 14px; max-height: 300px; overflow-y: auto; }}
  .passage-hdr {{ font-size: 12px; color: var(--accent); margin-bottom: 6px; font-family: monospace; }}
  .btn-group {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }}
  .choice {{ padding: 8px 14px; border-radius: 6px; border: 1px solid var(--border); background: #0f172a; color: var(--text); cursor: pointer; }}
  .choice.active-valid {{ background: #14532d; border-color: var(--green); }}
  .choice.active-needs_revision {{ background: #78350f; border-color: var(--amber); }}
  .choice.active-invalid {{ background: #7f1d1d; border-color: var(--red); }}
  .choice.active-true {{ background: #14532d; border-color: var(--green); }}
  .choice.active-false {{ background: #7f1d1d; border-color: var(--red); }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 720px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .nav {{ display: flex; justify-content: space-between; align-items: center; margin-top: 14px; }}
  .pill {{ font-size: 12px; padding: 3px 9px; border-radius: 999px; background: #0f172a; border: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <div class="title">NEPSE Cross-Script Eval — Blind Peer IAA Review</div>
  <div class="controls">
    <label style="font-size:13px;color:var(--muted);">Annotator ID:
      <input id="annotatorId" type="text" placeholder="e.g. peer_1" value="peer_1" style="width:120px;" />
    </label>
    <span id="counterPill" class="pill">0 / {len(blind_items)} done</span>
    <button class="primary" onclick="downloadJSON()">Download Completed JSON</button>
  </div>
</header>
<main>
  <div class="progress-wrap"><div id="progressBar" class="progress-bar"></div></div>
  <div id="cardContainer"></div>
  <div class="nav">
    <button onclick="go(-1)">← Previous</button>
    <span id="pageLabel" style="color:var(--muted);font-size:13px;"></span>
    <button onclick="go(1)">Next →</button>
  </div>
</main>
<script>
const ITEMS = {items_json};
const STORAGE_KEY = "nepse_peer_iaa_v1";
let idx = 0;
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");

function save() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateProgress();
}}

function isDone(qid) {{
  const r = state[qid];
  return r && r.verdict && typeof r.is_answerable === "boolean";
}}

function updateProgress() {{
  const done = ITEMS.filter(it => isDone(it.qid)).length;
  document.getElementById("counterPill").textContent = `${{done}} / ${{ITEMS.length}} done`;
  document.getElementById("progressBar").style.width = `${{(done / ITEMS.length) * 100}}%`;
}}

function setField(qid, key, val) {{
  state[qid] = state[qid] || {{ verdict: "", is_answerable: null, notes: "" }};
  state[qid][key] = val;
  save();
  render();
}}

function esc(s) {{
  return String(s || "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}

function render() {{
  const it = ITEMS[idx];
  const r = state[it.qid] || {{ verdict: "", is_answerable: null, notes: "" }};
  const passagesHtml = it.evidence_passages.map(p => `
    <div class="passage">
      <div class="passage-hdr">[${{esc(p.chunk_id)}}] • ${{esc(p.doc_id)}} • page ${{esc(p.page)}}</div>
      ${{esc(p.text)}}
    </div>
  `).join("");

  document.getElementById("cardContainer").innerHTML = `
    <div class="card">
      <div class="meta">
        <span><strong>Item ${{idx + 1}} of ${{ITEMS.length}}</strong> • <code>${{esc(it.qid)}}</code> • Authority: ${{esc(it.source_authority)}}</span>
        <span>${{isDone(it.qid) ? "✅ Completed" : "⏳ Pending"}}</span>
      </div>
      <div class="q-block"><div class="q-label">Devanagari Query</div><div>${{esc(it.query_devanagari)}}</div></div>
      <div class="q-block"><div class="q-label">Romanized Nepali Query</div><div>${{esc(it.query_romanized)}}</div></div>
      <div class="q-block"><div class="q-label">English Query</div><div>${{esc(it.query_english)}}</div></div>
      <div style="margin: 14px 0 6px; font-weight: 600; font-size: 14px;">Candidate Nepali Regulatory Passage(s)</div>
      ${{passagesHtml}}
      <div class="grid-2" style="margin-bottom: 14px;">
        <div class="q-block"><div class="q-label">Proposed Answer (EN)</div><div>${{esc(it.proposed_answer_en)}}</div></div>
        <div class="q-block"><div class="q-label">Proposed Answer (NE)</div><div>${{esc(it.proposed_answer_ne)}}</div></div>
      </div>
      <div class="grid-2">
        <div>
          <div class="q-label">1. Is this question answerable from the passage(s) above?</div>
          <div class="btn-group">
            <button class="choice ${{r.is_answerable === true ? "active-true" : ""}}" onclick="setField('${{it.qid}}','is_answerable',true)">Answerable (True)</button>
            <button class="choice ${{r.is_answerable === false ? "active-false" : ""}}" onclick="setField('${{it.qid}}','is_answerable',false)">Unanswerable (False)</button>
          </div>
        </div>
        <div>
          <div class="q-label">2. Overall item quality verdict (naturalness + accuracy)?</div>
          <div class="btn-group">
            <button class="choice ${{r.verdict === "valid" ? "active-valid" : ""}}" onclick="setField('${{it.qid}}','verdict','valid')">Valid</button>
            <button class="choice ${{r.verdict === "needs_revision" ? "active-needs_revision" : ""}}" onclick="setField('${{it.qid}}','verdict','needs_revision')">Needs Revision</button>
            <button class="choice ${{r.verdict === "invalid" ? "active-invalid" : ""}}" onclick="setField('${{it.qid}}','verdict','invalid')">Invalid</button>
          </div>
        </div>
      </div>
      <div style="margin-top: 14px;">
        <div class="q-label">3. Optional Reviewer Notes (max 300 chars)</div>
        <textarea rows="2" maxlength="300" style="width:100%;margin-top:4px;" oninput="state['${{it.qid}}']=state['${{it.qid}}']||{{verdict:'',is_answerable:null,notes:''}};state['${{it.qid}}'].notes=this.value;save();">${{esc(r.notes)}}</textarea>
      </div>
    </div>
  `;
  document.getElementById("pageLabel").textContent = `Item ${{idx + 1}} / ${{ITEMS.length}}`;
  updateProgress();
}}

function go(delta) {{
  idx = Math.max(0, Math.min(ITEMS.length - 1, idx + delta));
  render();
  window.scrollTo({{ top: 0, behavior: "smooth" }});
}}

function downloadJSON() {{
  const annotatorId = document.getElementById("annotatorId").value.trim().toLowerCase();
  if (!/^[a-z0-9_-]{{2,32}}$/.test(annotatorId)) {{
    alert("Annotator ID must be 2-32 chars of lowercase letters, digits, _ or - (e.g. peer_1).");
    return;
  }}
  const records = [];
  for (const it of ITEMS) {{
    const r = state[it.qid];
    if (r && r.verdict && typeof r.is_answerable === "boolean") {{
      records.push({{
        qid: it.qid,
        annotator_id: annotatorId,
        verdict: r.verdict,
        is_answerable: r.is_answerable,
        notes: (r.notes || "").trim().slice(0, 300),
      }});
    }}
  }}
  const blob = new Blob([JSON.stringify({{ annotator_id: annotatorId, records }}, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `peer_iaa_${{annotatorId}}.json`;
  a.click();
}}

render();
</script>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def load_peer_submission(path: Path) -> list[dict[str, Any]]:
    """Load peer annotations from either a JSON export (HTML app) or filled CSV."""
    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_list = payload["records"] if isinstance(payload, dict) and "records" in payload else payload
        for row in raw_list:
            rec = validate_peer_record(row)
            rec["qid"] = str(row["qid"])
            records.append(rec)
    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if not (row.get("verdict") or "").strip():
                    continue
                rec = validate_peer_record(row)
                rec["qid"] = str(row["qid"]).strip()
                records.append(rec)
    else:
        raise ValueError(f"Unsupported peer submission format: {path}")
    return records


def compute_peer_iaa_summary(
    eval_by_qid: Mapping[str, Mapping[str, Any]],
    submissions_by_annotator: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compute Cohen's kappa (vs. primary author & peer-vs-peer) and Fleiss' kappa."""
    annotators = sorted(submissions_by_annotator.keys())
    if not annotators:
        raise ValueError("No peer submissions provided.")

    vs_author: dict[str, Any] = {}
    for ann in annotators:
        sub = submissions_by_annotator[ann]
        shared_qids = sorted(q for q in sub if q in eval_by_qid)
        if not shared_qids:
            continue

        author_ans = [eval_by_qid[q].get("question_type") != "unanswerable" for q in shared_qids]
        peer_ans = [bool(sub[q]["is_answerable"]) for q in shared_qids]
        peer_verdicts = [str(sub[q]["verdict"]) for q in shared_qids]

        ans_agree = sum(1 for a, b in zip(author_ans, peer_ans, strict=True) if a == b) / len(shared_qids)
        ans_kappa = cohens_kappa(author_ans, peer_ans, labels=[False, True])
        valid_rate = sum(1 for v in peer_verdicts if v == "valid") / len(shared_qids)

        vs_author[ann] = {
            "n_items": len(shared_qids),
            "answerability_percent_agreement": round(ans_agree, 4),
            "answerability_cohens_kappa": round(ans_kappa, 4),
            "verdict_distribution": dict(Counter(peer_verdicts)),
            "verdict_valid_rate": round(valid_rate, 4),
        }

    pairwise: dict[str, Any] = {}
    for i in range(len(annotators)):
        for j in range(i + 1, len(annotators)):
            a, b = annotators[i], annotators[j]
            shared = sorted(set(submissions_by_annotator[a]) & set(submissions_by_annotator[b]))
            if not shared:
                continue
            a_ans = [bool(submissions_by_annotator[a][q]["is_answerable"]) for q in shared]
            b_ans = [bool(submissions_by_annotator[b][q]["is_answerable"]) for q in shared]
            a_ver = [str(submissions_by_annotator[a][q]["verdict"]) for q in shared]
            b_ver = [str(submissions_by_annotator[b][q]["verdict"]) for q in shared]
            pairwise[f"{a}__vs__{b}"] = {
                "n_items": len(shared),
                "answerability_percent_agreement": round(
                    sum(1 for x, y in zip(a_ans, b_ans, strict=True) if x == y) / len(shared), 4
                ),
                "answerability_cohens_kappa": round(
                    cohens_kappa(a_ans, b_ans, labels=[False, True]), 4
                ),
                "verdict_percent_agreement": round(
                    sum(1 for x, y in zip(a_ver, b_ver, strict=True) if x == y) / len(shared), 4
                ),
                "verdict_cohens_kappa": round(
                    cohens_kappa(a_ver, b_ver, labels=VALID_VERDICTS), 4
                ),
            }

    fleiss: dict[str, Any] | None = None
    if len(annotators) >= 2:
        common_qids = sorted(set.intersection(*(set(submissions_by_annotator[a]) for a in annotators)))
        if common_qids:
            ans_mat = [[bool(submissions_by_annotator[a][q]["is_answerable"]) for a in annotators] for q in common_qids]
            ver_mat = [[str(submissions_by_annotator[a][q]["verdict"]) for a in annotators] for q in common_qids]
            fleiss = {
                "n_items": len(common_qids),
                "n_raters": len(annotators),
                "answerability_fleiss_kappa": round(fleiss_kappa(ans_mat, labels=[False, True]), 4),
                "verdict_fleiss_kappa": round(fleiss_kappa(ver_mat, labels=VALID_VERDICTS), 4),
            }

    return {
        "annotators": annotators,
        "vs_primary_author": vs_author,
        "peer_vs_peer": pairwise,
        "fleiss_kappa": fleiss,
    }
