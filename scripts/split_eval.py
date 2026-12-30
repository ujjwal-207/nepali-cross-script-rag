#!/usr/bin/env python3
"""CLI to create and freeze chunk-disjoint stratified dev/test evaluation splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.split_eval import write_frozen_splits


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split nepse_cross_script_eval.jsonl into chunk-disjoint dev.jsonl (20%) and frozen test.jsonl (80%)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/eval/nepse_cross_script_eval.jsonl"),
        help="Input gold evaluation JSONL file.",
    )
    parser.add_argument(
        "--dev-out",
        type=Path,
        default=Path("data/eval/dev.jsonl"),
        help="Output dev split JSONL path.",
    )
    parser.add_argument(
        "--test-out",
        type=Path,
        default=Path("data/eval/test.jsonl"),
        help="Output frozen test split JSONL path.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("data/eval/split_manifest.json"),
        help="Output split manifest JSON path with SHA-256 checksums.",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.20,
        help="Target dev split proportion (default: 0.20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    args = parser.parse_args()

    manifest = write_frozen_splits(
        input_path=args.input,
        dev_path=args.dev_out,
        test_path=args.test_out,
        manifest_path=args.manifest_out,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
