#!/usr/bin/env python3
"""Local blind human-scoring web UI & agreement calculator for 50-sample judge calibration.

Launches a zero-dependency local web server (stdlib ThreadingHTTPServer) to score
the 50-sample manual validation CSV blindly (hiding LLM judge scores until all 50
are rated), persists every rating immediately back to the CSV, and computes
human-judge agreement (exact, within-1, Pearson r, binary Cohen's kappa) for
Faithfulness, Raw Judge Correctness, and E2E Judge Correctness.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_rag_judge import load_chunks_map, load_latest_records
from src.evaluation.generation_metrics import compute_judge_human_agreement

DEFAULT_CSV = Path(
    "results/generation/best_script_aware__gemini__gemini-3.5-flash-lite_test_manual_50.csv"
)
DEFAULT_JUDGED_JSONL = Path(
    "results/generation/best_script_aware__gemini__gemini-3.5-flash-lite_test_judged.jsonl"
)
DEFAULT_CHUNKS = Path("data/processed/chunks.jsonl")


class ManualScoreStore:
    """Thread-safe store for blind 50-sample human validation."""

    def __init__(
        self,
        csv_path: Path,
        judged_jsonl_path: Path,
        chunks_path: Path,
    ) -> None:
        self.csv_path = csv_path
        self.judged_jsonl_path = judged_jsonl_path
        self.chunks_path = chunks_path
        self.agreement_path = csv_path.with_name(f"{csv_path.stem}_agreement.json")
        self._lock = threading.Lock()

        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            self.fieldnames: list[str] = list(reader.fieldnames or [])
            self.rows: list[dict[str, str]] = list(reader)

        self.chunks_map = load_chunks_map(chunks_path) if chunks_path.is_file() else {}
        self.records_map: dict[tuple[str, str], dict[str, Any]] = {}
        if judged_jsonl_path.is_file():
            for rec in load_latest_records(judged_jsonl_path):
                self.records_map[(str(rec["qid"]), str(rec["script"]))] = rec

    def _save_csv_locked(self) -> None:
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        tmp.replace(self.csv_path)

    def _is_rated(self, row: dict[str, str]) -> bool:
        hf = (row.get("human_faithfulness") or "").strip()
        hc = (row.get("human_correctness") or "").strip()
        return hf in {"1", "2", "3", "4", "5"} and hc in {"1", "2", "3", "4", "5"}

    def get_items(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for idx, row in enumerate(self.rows):
                key = (row["qid"], row["script"])
                rec = self.records_map.get(key, {})
                gen = rec.get("generation", {})
                gold_ids = set(
                    x.strip()
                    for x in (row.get("gold_chunk_ids") or "").split(";")
                    if x.strip()
                )
                retrieved_ids = list(gen.get("retrieved_chunk_ids", []))
                context_chunks = []
                for cid in retrieved_ids:
                    ch = self.chunks_map.get(cid, {})
                    context_chunks.append(
                        {
                            "chunk_id": cid,
                            "is_gold": cid in gold_ids,
                            "source": ch.get("source", ""),
                            "doc_id": ch.get("doc_id", ""),
                            "page": ch.get("page"),
                            "text": ch.get("text", ""),
                        }
                    )
                is_unans = bool(
                    rec.get("expected_unanswerable")
                    or row.get("question_type") == "unanswerable"
                    or not gold_ids
                )
                items.append(
                    {
                        "index": idx,
                        "qid": row["qid"],
                        "script": row["script"],
                        "question_type": row["question_type"],
                        "is_unanswerable": is_unans,
                        "query": row["query"],
                        "gold_answer": row["gold_answer"],
                        "gold_answer_ne": rec.get("gold_answer_ne", ""),
                        "key_facts": rec.get("key_facts", []),
                        "gold_chunk_ids": list(gold_ids),
                        "model_answer": row["model_answer"],
                        "verified_citations": [
                            x for x in (row.get("verified_citations") or "").split(";") if x
                        ],
                        "hallucinated_citations": [
                            x for x in (row.get("hallucinated_citations") or "").split(";") if x
                        ],
                        "is_refusal": (row.get("is_refusal") or "").lower() == "true",
                        "context_chunks": context_chunks,
                        "human_faithfulness": (row.get("human_faithfulness") or "").strip(),
                        "human_correctness": (row.get("human_correctness") or "").strip(),
                        "human_notes": (row.get("human_notes") or "").strip(),
                        "rated": self._is_rated(row),
                    }
                )
            return items

    def save_rating(
        self,
        index: int,
        human_faithfulness: int,
        human_correctness: int,
        human_notes: str = "",
    ) -> dict[str, Any]:
        if human_faithfulness not in (1, 2, 3, 4, 5):
            raise ValueError("human_faithfulness must be 1..5")
        if human_correctness not in (1, 2, 3, 4, 5):
            raise ValueError("human_correctness must be 1..5")
        with self._lock:
            if index < 0 or index >= len(self.rows):
                raise IndexError(f"Invalid row index {index}")
            row = self.rows[index]
            row["human_faithfulness"] = str(human_faithfulness)
            row["human_correctness"] = str(human_correctness)
            row["human_notes"] = human_notes.strip()
            self._save_csv_locked()
            rated_count = sum(1 for r in self.rows if self._is_rated(r))
            return {"ok": True, "rated": rated_count, "total": len(self.rows)}

    def compute_agreement(self, save_file: bool = True) -> dict[str, Any]:
        with self._lock:
            rated_rows = [r for r in self.rows if self._is_rated(r)]
            if not rated_rows:
                return {"rated": 0, "total": len(self.rows), "error": "No rows rated yet."}

            jf, hf = [], []
            jc_raw, jc_e2e, hc = [], [], []
            disagreements: list[dict[str, Any]] = []

            for r in rated_rows:
                f_j = int(r["judge_faithfulness"])
                c_j = int(r["judge_correctness"])
                f_h = int(r["human_faithfulness"])
                c_h = int(r["human_correctness"])

                gold_ids = [x for x in (r.get("gold_chunk_ids") or "").split(";") if x.strip()]
                is_unans = (r.get("question_type") == "unanswerable") or (not gold_ids)
                is_ref = (r.get("is_refusal") or "").lower() == "true"
                c_e2e = 1 if ((not is_unans) and is_ref) else c_j

                jf.append(f_j)
                hf.append(f_h)
                jc_raw.append(c_j)
                jc_e2e.append(c_e2e)
                hc.append(c_h)

                if abs(f_j - f_h) >= 2 or abs(c_e2e - c_h) >= 2:
                    disagreements.append(
                        {
                            "qid": r["qid"],
                            "script": r["script"],
                            "question_type": r["question_type"],
                            "judge_f": f_j,
                            "human_f": f_h,
                            "judge_c_raw": c_j,
                            "judge_c_e2e": c_e2e,
                            "human_c": c_h,
                            "human_notes": r.get("human_notes", ""),
                        }
                    )

            report: dict[str, Any] = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "csv_path": str(self.csv_path),
                "rated": len(rated_rows),
                "total": len(self.rows),
                "faithfulness": compute_judge_human_agreement(jf, hf),
                "answer_correctness_raw_judge": compute_judge_human_agreement(jc_raw, hc),
                "answer_correctness_e2e_judge": compute_judge_human_agreement(jc_e2e, hc),
                "human_avg_faithfulness": round(sum(hf) / len(hf), 4),
                "human_avg_correctness": round(sum(hc) / len(hc), 4),
                "judge_avg_faithfulness": round(sum(jf) / len(jf), 4),
                "judge_avg_correctness_raw": round(sum(jc_raw) / len(jc_raw), 4),
                "judge_avg_correctness_e2e": round(sum(jc_e2e) / len(jc_e2e), 4),
                "large_disagreements_ge2": disagreements,
            }
            if save_file:
                self.agreement_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return report


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind 50-Sample Human Judge Calibration</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  .topbar {
    position: sticky; top: 0; z-index: 10; background: #0b1220; border-bottom: 1px solid var(--border);
    padding: 12px 20px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px; justify-content: space-between;
  }
  .title { font-weight: 700; font-size: 16px; }
  .pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e293b; border: 1px solid var(--border); }
  .pill.green { background: #14532d; border-color: #22c55e; color: #bbf7d0; }
  .pill.amber { background: #451a03; border-color: #f59e0b; color: #fde68a; }
  .pill.red { background: #450a0a; border-color: #ef4444; color: #fecaca; }
  .pill.blue { background: #0c4a6e; border-color: #38bdf8; color: #bae6fd; }
  .progress-wrap { display: flex; align-items: center; gap: 10px; }
  .bar { width: 160px; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--green); transition: width 0.2s; }
  .container { max-width: 1180px; margin: 18px auto 60px; padding: 0 18px; }
  .grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 14px; }
  .card h3 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .qtext { font-size: 17px; font-weight: 600; white-space: pre-wrap; }
  .ans-box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; white-space: pre-wrap; font-size: 14.5px; }
  .chunk { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; font-size: 13.5px; }
  .chunk.gold { border-color: var(--green); background: #052e16; }
  .chunk-hdr { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
  .chunk-txt { white-space: pre-wrap; max-height: 200px; overflow-y: auto; }
  .score-row { display: flex; gap: 8px; margin: 8px 0 4px; }
  .sbtn {
    flex: 1; padding: 10px 0; border-radius: 8px; border: 1px solid var(--border); background: #0f172a;
    color: var(--text); font-size: 16px; font-weight: 700; cursor: pointer; transition: all 0.12s;
  }
  .sbtn:hover { border-color: var(--accent); }
  .sbtn.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
  .rubric { font-size: 12px; color: var(--muted); margin-bottom: 12px; }
  textarea {
    width: 100%; min-height: 54px; background: #0f172a; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-family: inherit; font-size: 13.5px;
  }
  .btn {
    padding: 9px 15px; border-radius: 8px; border: 1px solid var(--border); background: #1e293b;
    color: var(--text); font-weight: 600; font-size: 13.5px; cursor: pointer;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.primary { background: var(--green); color: #052e16; border-color: var(--green); }
  .btn.accent { background: var(--accent); color: #0f172a; border-color: var(--accent); }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
  .nav-strip { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 14px; }
  .dot {
    width: 28px; height: 26px; border-radius: 6px; border: 1px solid var(--border); background: #0f172a;
    color: var(--muted); font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .dot.rated { background: #14532d; border-color: #22c55e; color: #bbf7d0; }
  .dot.cur { outline: 2px solid var(--accent); color: #fff; }
  .report-pre { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 13px; overflow-x: auto; white-space: pre-wrap; }
  .toast { font-size: 13px; color: var(--green); font-weight: 600; }
</style>
</head>
<body>
<div class="topbar">
  <div>
    <span class="title">Blind 50-Sample Human Judge Calibration</span>
    <span class="pill blue" style="margin-left:8px;">Judge Scores Hidden (Blind)</span>
  </div>
  <div class="progress-wrap">
    <span id="progText" style="font-size:13px;font-weight:600;">0 / 50</span>
    <div class="bar"><div id="barFill" class="bar-fill" style="width:0%"></div></div>
    <button class="btn" onclick="prevItem()">← Prev</button>
    <button class="btn" onclick="nextUnrated()">Next Unrated →</button>
    <button class="btn accent" onclick="computeAgreement()">Compute Agreement</button>
  </div>
</div>

<div class="container">
  <div id="navStrip" class="nav-strip"></div>

  <div class="grid">
    <div>
      <div class="card">
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;" id="metaBadges"></div>
        <h3>Question</h3>
        <div id="qText" class="qtext"></div>
      </div>

      <div class="card">
        <h3>Model Answer (to evaluate)</h3>
        <div id="modelAns" class="ans-box"></div>
        <div id="citBadges" style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;"></div>
      </div>

      <div class="card">
        <h3>Gold Answer &amp; Key Facts</h3>
        <div id="goldEn" class="ans-box" style="margin-bottom:8px;"></div>
        <div id="goldNe" class="ans-box" style="margin-bottom:8px;display:none;"></div>
        <ul id="keyFacts" style="margin:6px 0 0 18px;font-size:13.5px;color:#cbd5e1;"></ul>
      </div>
    </div>

    <div>
      <div class="card" style="position:sticky;top:66px;">
        <h3>Your Blind Rating (1–5)</h3>

        <label style="font-size:13px;font-weight:600;">1. Faithfulness (grounded in retrieved chunks?)</label>
        <div class="score-row" id="fRow"></div>
        <div class="rubric">5=Fully grounded (or valid refusal when chunks lack answer) · 4=Minor nuance · 3=Mixed · 2=Misreads · 1=Hallucinated</div>

        <label style="font-size:13px;font-weight:600;">2. End-to-End Answer Correctness (matches gold?)</label>
        <div class="score-row" id="cRow"></div>
        <div class="rubric">5=Fully accurate (or clean refusal on UNANSWERABLE) · 4=Minor detail missing · 3=Partial · 2=Wrong number/rule · 1=Wrong or false refusal</div>

        <label style="font-size:13px;font-weight:600;">Notes (optional)</label>
        <textarea id="notes" placeholder="Optional note (e.g. retrieval miss, multi-clause partial, etc.)"></textarea>

        <div class="actions">
          <button class="btn primary" onclick="saveAndNext()">Save &amp; Next (Enter)</button>
          <span id="toast" class="toast"></span>
        </div>

        <hr style="border:0;border-top:1px solid var(--border);margin:16px 0;">
        <h3>Retrieved Context Chunks (Green = Gold Chunk)</h3>
        <div id="chunksBox" style="max-height:420px;overflow-y:auto;"></div>
      </div>
    </div>
  </div>

  <div id="reportCard" class="card" style="display:none;margin-top:16px;">
    <h3>Human–Judge Agreement Report (Saved to JSON)</h3>
    <div id="reportBody" class="report-pre"></div>
  </div>
</div>

<script>
let items = [];
let cur = 0;
let selF = null;
let selC = null;

async function init() {
  const res = await fetch('/api/items');
  items = await res.json();
  const firstUnrated = items.findIndex(x => !x.rated);
  cur = firstUnrated >= 0 ? firstUnrated : 0;
  renderNav();
  renderCurrent();
}

function renderNav() {
  const strip = document.getElementById('navStrip');
  strip.innerHTML = '';
  const rated = items.filter(x => x.rated).length;
  document.getElementById('progText').textContent = `${rated} / ${items.length} rated`;
  document.getElementById('barFill').style.width = `${(rated / Math.max(items.length, 1)) * 100}%`;
  items.forEach((it, i) => {
    const b = document.createElement('button');
    b.className = 'dot' + (it.rated ? ' rated' : '') + (i === cur ? ' cur' : '');
    b.textContent = i + 1;
    b.title = `${it.qid} (${it.script}, ${it.question_type})`;
    b.onclick = () => { cur = i; renderNav(); renderCurrent(); };
    strip.appendChild(b);
  });
}

function renderScoreButtons(containerId, selected, onPick) {
  const el = document.getElementById(containerId);
  el.innerHTML = '';
  for (let v = 1; v <= 5; v++) {
    const b = document.createElement('button');
    b.className = 'sbtn' + (selected === v ? ' active' : '');
    b.textContent = v;
    b.onclick = () => onPick(v);
    el.appendChild(b);
  }
}

function renderCurrent() {
  const it = items[cur];
  if (!it) return;
  selF = it.human_faithfulness ? parseInt(it.human_faithfulness, 10) : null;
  selC = it.human_correctness ? parseInt(it.human_correctness, 10) : null;
  document.getElementById('notes').value = it.human_notes || '';
  document.getElementById('toast').textContent = '';

  const badges = [
    `<span class="pill">#${cur + 1} / ${items.length}</span>`,
    `<span class="pill blue">${it.qid}</span>`,
    `<span class="pill">${it.script}</span>`,
    `<span class="pill">${it.question_type}</span>`,
    it.is_unanswerable ? `<span class="pill amber">UNANSWERABLE (GOLD)</span>` : `<span class="pill green">ANSWERABLE (GOLD)</span>`,
    it.is_refusal ? `<span class="pill red">MODEL REFUSED</span>` : `<span class="pill">MODEL ANSWERED</span>`
  ];
  document.getElementById('metaBadges').innerHTML = badges.join('');
  document.getElementById('qText').textContent = it.query;
  document.getElementById('modelAns').textContent = it.model_answer;

  const cits = [];
  if (it.verified_citations.length) cits.push(`<span class="pill green">Verified: ${it.verified_citations.join(', ')}</span>`);
  if (it.hallucinated_citations.length) cits.push(`<span class="pill red">Hallucinated: ${it.hallucinated_citations.join(', ')}</span>`);
  document.getElementById('citBadges').innerHTML = cits.join('');

  document.getElementById('goldEn').textContent = it.gold_answer || '(unanswerable)';
  const gNe = document.getElementById('goldNe');
  if (it.gold_answer_ne) { gNe.style.display = 'block'; gNe.textContent = it.gold_answer_ne; }
  else { gNe.style.display = 'none'; }

  const kf = document.getElementById('keyFacts');
  kf.innerHTML = '';
  (it.key_facts || []).forEach(f => {
    const li = document.createElement('li'); li.textContent = f; kf.appendChild(li);
  });

  const cbox = document.getElementById('chunksBox');
  cbox.innerHTML = '';
  (it.context_chunks || []).forEach((ch, idx) => {
    const div = document.createElement('div');
    div.className = 'chunk' + (ch.is_gold ? ' gold' : '');
    div.innerHTML = `<div class="chunk-hdr"><strong>#${idx+1} ${ch.chunk_id} ${ch.is_gold ? '★ GOLD' : ''}</strong><span>${ch.source} p.${ch.page ?? '?'}</span></div><div class="chunk-txt"></div>`;
    div.querySelector('.chunk-txt').textContent = ch.text;
    cbox.appendChild(div);
  });

  const pickF = v => { selF = v; renderScoreButtons('fRow', selF, pickF); };
  const pickC = v => { selC = v; renderScoreButtons('cRow', selC, pickC); };
  renderScoreButtons('fRow', selF, pickF);
  renderScoreButtons('cRow', selC, pickC);
}

async function saveAndNext() {
  if (!selF || !selC) {
    document.getElementById('toast').textContent = 'Pick both Faithfulness (1-5) and Correctness (1-5)!';
    document.getElementById('toast').style.color = '#f59e0b';
    return;
  }
  const notes = document.getElementById('notes').value;
  const res = await fetch('/api/rate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ index: cur, human_faithfulness: selF, human_correctness: selC, human_notes: notes })
  });
  const data = await res.json();
  if (!res.ok) { alert(data.error || 'Save failed'); return; }
  items[cur].human_faithfulness = String(selF);
  items[cur].human_correctness = String(selC);
  items[cur].human_notes = notes;
  items[cur].rated = true;

  const nextIdx = items.findIndex((x, i) => i > cur && !x.rated);
  const anyUnrated = items.findIndex(x => !x.rated);
  if (nextIdx >= 0) cur = nextIdx;
  else if (anyUnrated >= 0) cur = anyUnrated;
  else if (cur < items.length - 1) cur++;

  renderNav();
  renderCurrent();
  document.getElementById('toast').textContent = `Saved! (${data.rated}/${data.total})`;
  document.getElementById('toast').style.color = '#22c55e';
}

function prevItem() { if (cur > 0) { cur--; renderNav(); renderCurrent(); } }
function nextUnrated() {
  const n = items.findIndex((x, i) => i > cur && !x.rated);
  if (n >= 0) cur = n;
  else if (cur < items.length - 1) cur++;
  renderNav(); renderCurrent();
}

async function computeAgreement() {
  const res = await fetch('/api/agreement');
  const data = await res.json();
  const card = document.getElementById('reportCard');
  card.style.display = 'block';
  document.getElementById('reportBody').textContent = JSON.stringify(data, null, 2);
  card.scrollIntoView({ behavior: 'smooth' });
}

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'Enter') { e.preventDefault(); saveAndNext(); }
});

init();
</script>
</body>
</html>
"""


def make_handler(store: ManualScoreStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/items":
                self._send_json(store.get_items())
                return
            if path == "/api/agreement":
                self._send_json(store.compute_agreement(save_file=True))
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/rate":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    result = store.save_rating(
                        index=int(body["index"]),
                        human_faithfulness=int(body["human_faithfulness"]),
                        human_correctness=int(body["human_correctness"]),
                        human_notes=str(body.get("human_notes", "")),
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(result)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch blind 50-sample human calibration UI or compute agreement."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--judged-jsonl", type=Path, default=DEFAULT_JUDGED_JSONL)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--compute-only",
        action="store_true",
        help="Compute and save agreement JSON without starting the web server.",
    )
    args = parser.parse_args()

    store = ManualScoreStore(args.csv, args.judged_jsonl, args.chunks)

    if args.compute_only:
        report = store.compute_agreement(save_file=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"Blind 50-Sample Scoring UI running at http://{args.host}:{args.port}/", flush=True)
    print(f"CSV file: {args.csv}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
