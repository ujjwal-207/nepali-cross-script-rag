"""Local interactive web review UI and backend for human evaluation verification.

Serves a zero-dependency local web application (stdlib ThreadingHTTPServer)
where the human reviewer inspects each candidate draft alongside its source
Nepali chunk (with highlighted verbatim evidence quote), edits queries/answers,
optionally adds Romanized spelling variants, and approves/discards/skips items.

Every approval is strictly validated with ``eval_schema.validate_item(...,
require_verified=True)`` and immediately persisted to ``data/eval/review_state.json``
and ``data/eval/verified_part1.jsonl`` (seeded with ``data/eval/seed_10.jsonl``).
"""

from __future__ import annotations

import json
import threading
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from src.evaluation.draft_triage import build_triage_queue
from src.evaluation.eval_schema import (
    load_chunks_index,
    normalize_ws,
    validate_item,
)

UI_HTML_PATH = Path(__file__).resolve().parent / "review_ui.html"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _normalize_edited_item(raw: dict[str, Any]) -> dict[str, Any]:
    """Apply safe Unicode NFC and whitespace normalization before schema validation."""
    item = dict(raw)
    for field in ("query_devanagari", "gold_answer_ne"):
        if isinstance(item.get(field), str):
            item[field] = unicodedata.normalize("NFC", normalize_ws(item[field]))
    for field in ("query_romanized", "query_english", "gold_answer", "notes"):
        if isinstance(item.get(field), str):
            item[field] = normalize_ws(item[field])
    if isinstance(item.get("query_romanized_variants"), list):
        item["query_romanized_variants"] = [
            normalize_ws(str(v))
            for v in item["query_romanized_variants"]
            if normalize_ws(str(v))
        ]
    if isinstance(item.get("key_facts"), list):
        item["key_facts"] = [
            normalize_ws(str(k))
            for k in item["key_facts"]
            if normalize_ws(str(k))
        ]
    if isinstance(item.get("gold_evidence_quotes"), list):
        cleaned_quotes = []
        for qobj in item["gold_evidence_quotes"]:
            if isinstance(qobj, dict):
                cleaned_quotes.append(
                    {
                        "chunk_id": str(qobj.get("chunk_id", "")).strip(),
                        "quote": normalize_ws(str(qobj.get("quote", ""))),
                    }
                )
        item["gold_evidence_quotes"] = cleaned_quotes
    return item


class ReviewStore:
    """Thread-safe state manager for human evaluation verification."""

    def __init__(
        self,
        *,
        chunks_path: Path = Path("data/processed/chunks.jsonl"),
        draft_path: Path = Path("data/eval/draft_qa.jsonl"),
        seed_path: Path = Path("data/eval/seed_10.jsonl"),
        state_path: Path = Path("data/eval/review_state.json"),
        verified_output_path: Path = Path("data/eval/verified_part1.jsonl"),
        triage_report_path: Path = Path("data/eval/draft_triage_report.json"),
        target_verified: int = 150,
        include_seed: bool = True,
    ) -> None:
        self.chunks_path = chunks_path
        self.draft_path = draft_path
        self.seed_path = seed_path
        self.state_path = state_path
        self.verified_output_path = verified_output_path
        self.triage_report_path = triage_report_path
        self.target_verified = target_verified
        self.include_seed = include_seed
        self._lock = threading.Lock()

        self.chunks_index = load_chunks_index(chunks_path)
        self.seed_items: list[dict[str, Any]] = (
            _load_jsonl(seed_path) if include_seed and seed_path.exists() else []
        )
        draft_list = _load_jsonl(draft_path)
        self.drafts_by_qid: dict[str, dict[str, Any]] = {it["qid"]: it for it in draft_list}

        # Build or load triage queue
        self.triage = build_triage_queue(draft_list)
        triage_report_path.parent.mkdir(parents=True, exist_ok=True)
        triage_report_path.write_text(
            json.dumps(self.triage, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.ordered_qids: list[str] = list(self.triage["ordered_qids"])

        # Load persisted review decisions
        self.decisions: dict[str, dict[str, Any]] = {}
        self._state_mtime_ns: int | None = None
        self._reload_state_locked()

        # Ensure verified_part1.jsonl is initialized cleanly (with seed_10 if enabled)
        self._write_verified_jsonl_locked()

    def _reload_state_locked(self) -> None:
        """Reload decisions from disk if review_state.json changed externally."""
        if not self.state_path.exists():
            return
        try:
            mtime_ns = self.state_path.stat().st_mtime_ns
        except OSError:
            return
        if self._state_mtime_ns is not None and mtime_ns == self._state_mtime_ns:
            return
        raw_state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if isinstance(raw_state, dict) and isinstance(raw_state.get("decisions"), dict):
            self.decisions = raw_state["decisions"]
        self._state_mtime_ns = mtime_ns

    def _verified_items_locked(self) -> list[dict[str, Any]]:
        approved = [
            rec["item"]
            for qid, rec in self.decisions.items()
            if rec.get("status") == "approved" and isinstance(rec.get("item"), dict)
        ]
        approved.sort(key=lambda it: it["qid"])
        return list(self.seed_items) + approved

    def _write_verified_jsonl_locked(self) -> None:
        self.verified_output_path.parent.mkdir(parents=True, exist_ok=True)
        all_verified = self._verified_items_locked()
        tmp_path = self.verified_output_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for item in all_verified:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        tmp_path.replace(self.verified_output_path)

    def _save_state_locked(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "target_verified": self.target_verified,
            "include_seed": self.include_seed,
            "decisions": self.decisions,
        }
        tmp_path = self.state_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.state_path)
        try:
            self._state_mtime_ns = self.state_path.stat().st_mtime_ns
        except OSError:
            self._state_mtime_ns = None
        self._write_verified_jsonl_locked()

    def validate_candidate(
        self, candidate: dict[str, Any], *, current_qid: str | None = None
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        """Normalize and validate an edited candidate against schema, corpus, and uniqueness."""
        normalized = _normalize_edited_item(candidate)
        normalized["verified_by_human"] = True
        errors, warnings = validate_item(
            normalized,
            self.chunks_index,
            require_verified=True,
            allow_english_chunks=False,
        )

        # Check query uniqueness against seed + other approved items
        with self._lock:
            self._reload_state_locked()
            existing = self._verified_items_locked()
        qid_self = current_qid or normalized.get("qid")
        for other in existing:
            if other.get("qid") == qid_self:
                continue
            for field_name in ("query_english", "query_romanized", "query_devanagari"):
                v_new = normalized.get(field_name)
                v_old = other.get(field_name)
                if (
                    isinstance(v_new, str)
                    and isinstance(v_old, str)
                    and normalize_ws(v_new).lower() == normalize_ws(v_old).lower()
                ):
                    errors.append(
                        f"[{qid_self}] Duplicate {field_name} matches already-verified {other['qid']}"
                    )

        return normalized, errors, warnings

    def get_state_summary(self) -> dict[str, Any]:
        """Return progress stats and compact queue metadata for the UI."""
        with self._lock:
            self._reload_state_locked()
            verified_items = self._verified_items_locked()
            status_counts: Counter[str] = Counter()
            queue: list[dict[str, Any]] = []

            for qid in self.ordered_qids:
                draft = self.drafts_by_qid[qid]
                dec = self.decisions.get(qid)
                status = dec["status"] if dec else "pending"
                status_counts[status] += 1
                triage_info = self.triage["items"][qid]
                queue.append(
                    {
                        "qid": qid,
                        "status": status,
                        "source_authority": draft["source_authority"],
                        "question_type": draft["question_type"],
                        "tier": triage_info["tier"],
                        "score": triage_info["score"],
                        "flags": triage_info["flags"],
                        "target_doc_id": triage_info["target_doc_id"],
                        "preview": draft["query_romanized"][:80],
                    }
                )

            by_auth = Counter(it["source_authority"] for it in verified_items)
            by_qtype = Counter(it["question_type"] for it in verified_items)
            code_mixed = sum(1 for it in verified_items if it.get("code_mixed_romanized"))
            with_variants = sum(
                1 for it in verified_items if it.get("query_romanized_variants")
            )

            next_pending = next((q["qid"] for q in queue if q["status"] == "pending"), None)

            return {
                "target_verified": self.target_verified,
                "seed_count": len(self.seed_items),
                "approved_drafts": status_counts["approved"],
                "total_verified": len(verified_items),
                "discarded": status_counts["discarded"],
                "skipped": status_counts["skipped"],
                "pending": status_counts["pending"],
                "total_drafts": len(self.ordered_qids),
                "by_source_authority": dict(sorted(by_auth.items())),
                "by_question_type": dict(sorted(by_qtype.items())),
                "code_mixed_verified": code_mixed,
                "with_romanized_variants": with_variants,
                "verified_output_path": str(self.verified_output_path),
                "next_pending_qid": next_pending,
                "queue": queue,
            }

    def get_item_detail(self, qid: str) -> dict[str, Any] | None:
        """Return full draft/approved item, triage info, and grounded source chunks."""
        with self._lock:
            self._reload_state_locked()
            draft = self.drafts_by_qid.get(qid)
            if draft is None:
                return None
            dec = self.decisions.get(qid)
            active_item = dec["item"] if dec and isinstance(dec.get("item"), dict) else draft
            status = dec["status"] if dec else "pending"
            reason = dec.get("reason", "") if dec else ""
            triage_info = self.triage["items"][qid]

        chunks_payload = []
        for cid in active_item.get("gold_chunk_ids", []):
            ch = self.chunks_index.get(cid)
            if ch:
                chunks_payload.append(
                    {
                        "chunk_id": ch["chunk_id"],
                        "doc_id": ch["doc_id"],
                        "title": ch.get("title", ""),
                        "source": ch.get("source", ""),
                        "page": ch.get("page"),
                        "page_end": ch.get("page_end"),
                        "section": ch.get("section", ""),
                        "word_count": ch.get("word_count"),
                        "text": ch["text"],
                    }
                )

        return {
            "qid": qid,
            "status": status,
            "reason": reason,
            "triage": triage_info,
            "item": active_item,
            "original_draft": draft,
            "chunks": chunks_payload,
        }

    def record_decision(
        self,
        *,
        qid: str,
        action: str,
        item: dict[str, Any] | None = None,
        reason: str = "",
    ) -> tuple[bool, dict[str, Any]]:
        """Apply approve/discard/skip/reset decision and persist to disk."""
        if qid not in self.drafts_by_qid:
            return False, {"errors": [f"Unknown qid: {qid}"]}

        if action == "approve":
            if not isinstance(item, dict):
                return False, {"errors": ["Approval requires the edited item payload."]}
            normalized, errors, warnings = self.validate_candidate(item, current_qid=qid)
            if errors:
                return False, {"errors": errors, "warnings": warnings}
            with self._lock:
                self._reload_state_locked()
                self.decisions[qid] = {
                    "status": "approved",
                    "reason": reason.strip(),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "item": normalized,
                }
                self._save_state_locked()
            return True, {"warnings": warnings, "state": self.get_state_summary()}

        if action in ("discard", "skip"):
            with self._lock:
                self._reload_state_locked()
                self.decisions[qid] = {
                    "status": "discarded" if action == "discard" else "skipped",
                    "reason": reason.strip(),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                self._save_state_locked()
            return True, {"warnings": [], "state": self.get_state_summary()}

        if action == "reset":
            with self._lock:
                self._reload_state_locked()
                self.decisions.pop(qid, None)
                self._save_state_locked()
            return True, {"warnings": [], "state": self.get_state_summary()}

        return False, {"errors": [f"Unsupported action: {action!r}"]}


def make_handler(store: ReviewStore) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP request handler bound to a ReviewStore instance."""
    ui_html = UI_HTML_PATH.read_text(encoding="utf-8")

    class ReviewRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet unless debugging
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send_html(ui_html)
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, store.get_state_summary())
                return
            if path.startswith("/api/item/"):
                qid = unquote(path[len("/api/item/") :]).strip("/")
                detail = store.get_item_detail(qid)
                if detail is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown qid: {qid}"})
                else:
                    self._send_json(HTTPStatus.OK, detail)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"errors": [f"Invalid JSON: {exc}"]})
                return

            if path == "/api/validate":
                cand = body.get("item")
                if not isinstance(cand, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"errors": ["Missing 'item' object"]})
                    return
                _norm, errors, warnings = store.validate_candidate(
                    cand, current_qid=cand.get("qid")
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"valid": len(errors) == 0, "errors": errors, "warnings": warnings},
                )
                return

            if path == "/api/decision":
                qid = str(body.get("qid", "")).strip()
                action = str(body.get("action", "")).strip()
                ok, result = store.record_decision(
                    qid=qid,
                    action=action,
                    item=body.get("item"),
                    reason=str(body.get("reason", "")),
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    return ReviewRequestHandler


def create_server(
    store: ReviewStore,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the local evaluation review UI."""
    return ThreadingHTTPServer((host, port), make_handler(store))
