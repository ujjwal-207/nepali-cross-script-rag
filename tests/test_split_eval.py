"""Unit and integrity tests for chunk-disjoint stratified dev/test splits."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.split_eval import (
    sha256_file,
    stratified_chunk_disjoint_split,
    verify_split_integrity,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_split_determinism_and_zero_chunk_leakage() -> None:
    full_path = Path("data/eval/nepse_cross_script_eval.jsonl")
    items = _load_jsonl(full_path)

    dev_a, test_a = stratified_chunk_disjoint_split(items, dev_ratio=0.20, seed=42)
    dev_b, test_b = stratified_chunk_disjoint_split(items, dev_ratio=0.20, seed=42)

    assert [x["qid"] for x in dev_a] == [x["qid"] for x in dev_b]
    assert [x["qid"] for x in test_a] == [x["qid"] for x in test_b]

    integrity = verify_split_integrity(items, dev_a, test_a)
    assert integrity["shared_qids"] == 0
    assert integrity["shared_gold_chunks"] == 0
    assert 0.18 <= integrity["dev_ratio_actual"] <= 0.22


def test_frozen_split_manifest_checksums_and_coverage() -> None:
    manifest_path = Path("data/eval/split_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for key in ("full", "dev", "test"):
        entry = manifest["files"][key]
        p = Path(entry["path"])
        assert p.exists(), f"Missing frozen split file: {p}"
        assert sha256_file(p) == entry["sha256"], f"Frozen split modified: {p}"

    full_items = _load_jsonl(Path(manifest["files"]["full"]["path"]))
    dev_items = _load_jsonl(Path(manifest["files"]["dev"]["path"]))
    test_items = _load_jsonl(Path(manifest["files"]["test"]["path"]))

    integrity = verify_split_integrity(full_items, dev_items, test_items)
    assert integrity["shared_gold_chunks"] == 0

    # Ensure every question type and all 4 unanswerable reasons appear in both dev and test
    for split_name, split_items in (("dev", dev_items), ("test", test_items)):
        qtypes = {i["question_type"] for i in split_items}
        assert {"factual", "numerical", "policy_rule", "multi_clause", "unanswerable"}.issubset(
            qtypes
        ), f"Missing question_type in {split_name}: {qtypes}"

        reasons = {
            i["unanswerable_reason"]
            for i in split_items
            if i["question_type"] == "unanswerable"
        }
        assert reasons == {
            "live_market_data",
            "out_of_corpus_regulation",
            "false_premise",
            "entity_specific_disclosure",
        }, f"Missing unanswerable_reason in {split_name}: {reasons}"
