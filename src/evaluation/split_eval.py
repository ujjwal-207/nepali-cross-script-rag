"""Deterministic chunk-disjoint stratified dev/test splitter for NEPSE Cross-Script RAG.

Groups answerable items into connected components over shared ``gold_chunk_ids`` so
no gold evidence chunk ever appears in both ``dev.jsonl`` and ``test.jsonl`` (preventing
retrieval/prompt-tuning leakage into the frozen test split), then greedily assigns groups
to match target proportions across ``question_type``, ``source_authority``, ``difficulty``,
``unanswerable_reason``, and ``has_romanized_variants``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_chunk_disjoint_groups(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition items into connected components sharing any gold_chunk_id.

    Unanswerable items (empty gold_chunk_ids) each form their own singleton group.
    """
    parent: dict[str, str] = {it["qid"]: it["qid"] for it in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    chunk_to_qids: dict[str, list[str]] = {}
    for it in items:
        for cid in it.get("gold_chunk_ids", []):
            chunk_to_qids.setdefault(cid, []).append(it["qid"])

    for qids in chunk_to_qids.values():
        first = qids[0]
        for other in qids[1:]:
            union(first, other)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        grouped.setdefault(find(it["qid"]), []).append(it)

    # Sort deterministically by smallest qid in each group
    groups = [sorted(g, key=lambda x: x["qid"]) for g in grouped.values()]
    groups.sort(key=lambda g: g[0]["qid"])
    return groups


def _item_strata(item: dict[str, Any]) -> list[tuple[str, str]]:
    strata = [
        ("question_type", str(item["question_type"])),
        ("source_authority", str(item["source_authority"])),
        ("difficulty", str(item["difficulty"])),
        ("has_variants", "yes" if item.get("query_romanized_variants") else "no"),
    ]
    if item.get("unanswerable_reason"):
        strata.append(("unanswerable_reason", str(item["unanswerable_reason"])))
    return strata


def stratified_chunk_disjoint_split(
    items: list[dict[str, Any]],
    *,
    dev_ratio: float = 0.20,
    seed: int = 42,
    num_trials: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split items into chunk-disjoint (dev, test) preserving multi-label strata.

    Unanswerable items (empty gold_chunk_ids) are stratified separately by
    ``unanswerable_reason`` so both dev and test cover every abstention category.
    Answerable items are grouped into connected components over shared
    ``gold_chunk_ids`` and partitioned via deterministic multi-start optimization
    for tight proportion matching with zero chunk leakage.
    """
    if not (0.0 < dev_ratio < 1.0):
        raise ValueError(f"dev_ratio must be in (0, 1), got {dev_ratio}")

    rng = random.Random(seed)

    unans_items = [it for it in items if it["question_type"] == "unanswerable"]
    ans_items = [it for it in items if it["question_type"] != "unanswerable"]

    # 1. Stratify unanswerable items by unanswerable_reason
    dev_unans: list[dict[str, Any]] = []
    test_unans: list[dict[str, Any]] = []
    by_reason: dict[str, list[dict[str, Any]]] = {}
    for it in unans_items:
        by_reason.setdefault(str(it.get("unanswerable_reason", "")), []).append(it)

    target_dev_unans = round(len(unans_items) * dev_ratio)
    reason_keys = sorted(by_reason.keys())
    for rk in reason_keys:
        by_reason[rk].sort(key=lambda x: x["qid"])
        rng.shuffle(by_reason[rk])

    # Round-robin across reasons so every unanswerable_reason is represented in dev
    idx = 0
    while len(dev_unans) < target_dev_unans and any(by_reason[rk] for rk in reason_keys):
        rk = reason_keys[idx % len(reason_keys)]
        idx += 1
        if by_reason[rk]:
            dev_unans.append(by_reason[rk].pop(0))
    for rk in reason_keys:
        test_unans.extend(by_reason[rk])

    # 2. Partition answerable chunk-disjoint groups via deterministic multi-start search
    groups = build_chunk_disjoint_groups(ans_items)
    target_dev_ans = round(len(ans_items) * dev_ratio)

    total_strata: Counter[tuple[str, str]] = Counter()
    for it in ans_items:
        for st in _item_strata(it):
            total_strata[st] += 1
    target_dev_strata = {st: cnt * dev_ratio for st, cnt in total_strata.items()}

    dim_weights = {
        "question_type": 5.0,
        "source_authority": 4.0,
        "difficulty": 2.0,
        "has_variants": 1.5,
    }

    group_strata_list = []
    for g in groups:
        gs: Counter[tuple[str, str]] = Counter()
        for it in g:
            for st in _item_strata(it):
                gs[st] += 1
        group_strata_list.append((g, gs))

    def _loss(dev_n: int, strata_counts: Counter[tuple[str, str]]) -> float:
        size_err = ((dev_n - target_dev_ans) / max(1.0, float(target_dev_ans))) ** 2 * 25.0
        strata_err = 0.0
        for st, tgt in target_dev_strata.items():
            w = dim_weights.get(st[0], 1.0)
            strata_err += w * ((strata_counts[st] - tgt) / max(1.0, tgt)) ** 2
        return size_err + strata_err

    best_loss = float("inf")
    best_dev_ans: list[dict[str, Any]] = []
    best_test_ans: list[dict[str, Any]] = []

    for _ in range(num_trials):
        order = list(range(len(group_strata_list)))
        rng.shuffle(order)
        cur_dev: list[dict[str, Any]] = []
        cur_test: list[dict[str, Any]] = []
        cur_strata: Counter[tuple[str, str]] = Counter()

        for gi in order:
            g, gs = group_strata_list[gi]
            cand_n = len(cur_dev) + len(g)
            if cand_n <= target_dev_ans + 2:
                cand_strata = cur_strata + gs
                if _loss(cand_n, cand_strata) < _loss(len(cur_dev), cur_strata):
                    cur_dev.extend(g)
                    cur_strata = cand_strata
                    continue
            cur_test.extend(g)

        final_loss = _loss(len(cur_dev), cur_strata)
        if final_loss < best_loss:
            best_loss = final_loss
            best_dev_ans = cur_dev
            best_test_ans = cur_test

    dev_items = sorted(dev_unans + best_dev_ans, key=lambda x: x["qid"])
    test_items = sorted(test_unans + best_test_ans, key=lambda x: x["qid"])
    return dev_items, test_items


def summarize_split(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(items),
        "by_question_type": dict(sorted(Counter(i["question_type"] for i in items).items())),
        "by_source_authority": dict(sorted(Counter(i["source_authority"] for i in items).items())),
        "by_difficulty": dict(sorted(Counter(i["difficulty"] for i in items).items())),
        "by_unanswerable_reason": dict(
            sorted(
                Counter(
                    i["unanswerable_reason"]
                    for i in items
                    if i.get("unanswerable_reason")
                ).items()
            )
        ),
        "code_mixed_romanized": sum(1 for i in items if i.get("code_mixed_romanized")),
        "items_with_romanized_variants": sum(
            1 for i in items if i.get("query_romanized_variants")
        ),
        "unique_gold_chunks": len({c for i in items for c in i.get("gold_chunk_ids", [])}),
        "unique_target_docs": len({d for i in items for d in i.get("target_doc_ids", [])}),
    }


def verify_split_integrity(
    full_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify exact partition, zero qid overlap, and zero gold-chunk leakage."""
    full_qids = {i["qid"] for i in full_items}
    dev_qids = {i["qid"] for i in dev_items}
    test_qids = {i["qid"] for i in test_items}

    assert dev_qids.isdisjoint(test_qids), "QID overlap between dev and test!"
    assert (dev_qids | test_qids) == full_qids, "Dev + test does not equal full dataset!"
    assert len(dev_items) + len(test_items) == len(full_items), "Item count mismatch!"

    dev_chunks = {c for i in dev_items for c in i.get("gold_chunk_ids", [])}
    test_chunks = {c for i in test_items for c in i.get("gold_chunk_ids", [])}
    shared_chunks = sorted(dev_chunks & test_chunks)
    assert not shared_chunks, f"Gold chunk leakage detected: {shared_chunks}"

    return {
        "total_items": len(full_items),
        "dev_items": len(dev_items),
        "test_items": len(test_items),
        "dev_ratio_actual": round(len(dev_items) / len(full_items), 4),
        "test_ratio_actual": round(len(test_items) / len(full_items), 4),
        "shared_qids": 0,
        "shared_gold_chunks": 0,
    }


def write_frozen_splits(
    *,
    input_path: Path = Path("data/eval/nepse_cross_script_eval.jsonl"),
    dev_path: Path = Path("data/eval/dev.jsonl"),
    test_path: Path = Path("data/eval/test.jsonl"),
    manifest_path: Path = Path("data/eval/split_manifest.json"),
    dev_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    full_items = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_items, test_items = stratified_chunk_disjoint_split(
        full_items, dev_ratio=dev_ratio, seed=seed
    )
    integrity = verify_split_integrity(full_items, dev_items, test_items)

    for out_p, rows in ((dev_path, dev_items), (test_path, test_items)):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_method": "chunk_disjoint_multi_label_stratified",
        "seed": seed,
        "target_dev_ratio": dev_ratio,
        "integrity": integrity,
        "files": {
            "full": {"path": str(input_path), "sha256": sha256_file(input_path)},
            "dev": {"path": str(dev_path), "sha256": sha256_file(dev_path)},
            "test": {"path": str(test_path), "sha256": sha256_file(test_path)},
        },
        "full_summary": summarize_split(full_items),
        "dev_summary": summarize_split(dev_items),
        "test_summary": summarize_split(test_items),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
