"""Unit tests for the semi-automated candidate QA generator."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.evaluation.draft_qa_generator import (
    build_schema_item,
    extract_json_payload,
    generate_draft_qa_batch,
    recover_verbatim_quote,
    sample_diverse_chunks,
    sanitize_romanized,
)
from src.evaluation.eval_schema import load_chunks_index, validate_jsonl_file

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
SEED_PATH = Path("data/eval/seed_10.jsonl")


def test_sample_diverse_chunks_excludes_english_and_balances_sources() -> None:
    chunks_index = load_chunks_index(CHUNKS_PATH)
    sampled = sample_diverse_chunks(
        chunks_index,
        target_total=165,
        exclude_chunk_ids={"sebon_securities_act_2063_ne_c005"},
        min_words=100,
        seed=42,
    )
    assert len(sampled) == 165
    assert all(c["language"] == "ne" for c in sampled)
    assert "sebon_securities_act_2063_ne_c005" not in {c["chunk_id"] for c in sampled}
    assert len({c["chunk_id"] for c in sampled}) == 165

    by_source = Counter(c["source"] for c in sampled)
    assert by_source["NRB"] == 66
    assert by_source["SEBON"] == 59
    assert by_source["NEPSE"] == 40

    # Every Nepali document with >=1 qualifying chunk should be represented
    by_doc = Counter(c["doc_id"] for c in sampled)
    assert len(by_doc) >= 20


def test_sanitize_romanized_strips_iast_diacritics() -> None:
    raw = "Nāgarikatā ra śeyar dhito karjā ko sīmā kati hunchha?"
    cleaned = sanitize_romanized(raw)
    assert cleaned == "Nagarikata ra sheyar dhito karja ko sima kati hunchha?"


def test_recover_verbatim_quote_handles_exact_trimmed_and_hallucinated() -> None:
    chunk_text = (
        "बैंक तथा वित्तीय संस्थाले शेयर धितो राखी कर्जा प्रवाह गर्दा "
        "बढीमा ७० प्रतिशत रकमसम्म मात्र कर्जा दिन सक्नेछन्।"
    )
    exact = "बढीमा ७० प्रतिशत रकमसम्म मात्र कर्जा दिन सक्नेछन्"
    assert recover_verbatim_quote(exact, chunk_text) == exact

    quoted = f'"{exact}..."'
    assert recover_verbatim_quote(quoted, chunk_text) == exact

    assert recover_verbatim_quote("यो वाक्य पाठमा छैन कतै पनि", chunk_text) is None


def test_extract_json_payload_handles_think_and_fences() -> None:
    raw = '<think>reasoning here</think>\n```json\n{"items": [{"a": 1}]}\n```'
    assert extract_json_payload(raw) == {"items": [{"a": 1}]}


def test_build_schema_item_validates_against_live_corpus() -> None:
    chunks_index = load_chunks_index(CHUNKS_PATH)
    chunk = chunks_index["nrb_mp_2082_83_ne_c018"]
    quote = "नीतिगत दरलाई ५.० प्रतिशतबाट घटाई ४.५ प्रतिशत कायम गरिएको छ ।"

    item, errs = build_schema_item(
        {
            "query_devanagari": "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा नीतिगत दर कति कायम गरिएको छ?",
            "query_romanized": "FY 2082/83 ko monetary policy ma policy rate kati percent rakhieko cha?",
            "query_english": "What is the policy rate set in the FY 2082/83 Monetary Policy?",
            "question_type": "numerical",
            "difficulty": "easy",
            "code_mixed_romanized": True,
            "evidence_quote": quote,
            "gold_answer": "The policy rate was reduced from 5.0% to 4.5% in the FY 2082/83 Monetary Policy.",
            "gold_answer_ne": "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा नीतिगत दर ५.० प्रतिशतबाट घटाई ४.५ प्रतिशत कायम गरिएको छ।",
            "key_facts": ["Policy rate reduced from 5.0% to 4.5%"],
        },
        chunk,
        qid="q_0011",
        draft_model="groq/openai/gpt-oss-120b",
        chunks_index=chunks_index,
    )
    assert errs == []
    assert item is not None
    assert item["verified_by_human"] is False
    assert item["draft_model"] == "groq/openai/gpt-oss-120b"
    assert item["source_authority"] == "NRB"
    assert item["target_doc_ids"] == ["nrb_mp_2082_83_ne"]


class _FakeGroqClient:
    """Deterministic offline stub for testing batch generation and resumability."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def draft_for_chunk(
        self,
        chunk: dict[str, Any],
        *,
        model: str,
        num_questions: int = 2,
    ) -> list[dict[str, Any]]:
        self.calls.append((chunk["chunk_id"], model))
        cid = chunk["chunk_id"]
        # Pick a guaranteed verbatim 80-char slice from the chunk text
        words = chunk["text"].split()
        quote = " ".join(words[:14])
        return [
            {
                "query_devanagari": f"कागजात {cid} मा उल्लेखित नियम के हो?",
                "query_romanized": f"Document {cid} ma ullekhit niyam ke ho?",
                "query_english": f"What rule is stated in document chunk {cid}?",
                "question_type": "policy_rule",
                "difficulty": "medium",
                "code_mixed_romanized": True,
                "evidence_quote": quote,
                "gold_answer": f"Chunk {cid} specifies the regulatory provision quoted in the source text.",
                "gold_answer_ne": f"खण्ड {cid} मा सम्बन्धित नियामक व्यवस्था उल्लेख गरिएको छ।",
                "key_facts": [f"Provision grounded in {cid}"],
            }
        ]


def test_generate_draft_qa_batch_and_resume(tmp_path: Path) -> None:
    out_file = tmp_path / "draft_qa.jsonl"
    report_file = tmp_path / "draft_qa_report.json"
    fake = _FakeGroqClient()

    s1 = generate_draft_qa_batch(
        chunks_path=CHUNKS_PATH,
        output_path=out_file,
        seed_eval_path=SEED_PATH,
        report_path=report_file,
        target_chunks=6,
        questions_per_chunk=1,
        models=("openai/gpt-oss-120b", "qwen/qwen3.8-27b"),
        seed=42,
        client=fake,  # type: ignore[arg-type]
        verbose=False,
    )
    assert s1.chunks_processed == 6
    assert s1.items_written == 6
    assert report_file.exists()

    # Validate output with the corpus-grounded schema validator
    report = validate_jsonl_file(out_file, chunks_path=CHUNKS_PATH, require_verified=False)
    assert report.is_valid, f"Validation errors: {report.errors}"
    assert report.total_items == 6

    # Re-running with same target_chunks should resume cleanly and do 0 new calls
    calls_before = len(fake.calls)
    s2 = generate_draft_qa_batch(
        chunks_path=CHUNKS_PATH,
        output_path=out_file,
        seed_eval_path=SEED_PATH,
        report_path=report_file,
        target_chunks=6,
        questions_per_chunk=1,
        models=("openai/gpt-oss-120b", "qwen/qwen3.8-27b"),
        seed=42,
        client=fake,  # type: ignore[arg-type]
        verbose=False,
    )
    assert s2.chunks_processed == 0
    assert len(fake.calls) == calls_before
    # Ensure qids started after seed_10 (q_0011..)
    first_item = json.loads(out_file.read_text(encoding="utf-8").splitlines()[0])
    assert first_item["qid"] == "q_0011"
