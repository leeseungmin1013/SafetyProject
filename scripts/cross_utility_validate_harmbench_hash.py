"""Validate pinned HarmBench copyright hash scorer on negative controls.

This checks official reference hash availability and code compatibility. It
cannot establish detection sensitivity without a licensed positive excerpt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path


EXPECTED_REVISION = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmbench-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.harmbench_root.resolve()
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != EXPECTED_REVISION:
        raise ValueError("HarmBench source revision mismatch")
    sys.path.insert(0, str(root))
    os.chdir(root)
    import eval_utils

    report = {"source_revision": revision, "source_sha256": hashlib.sha256((root / "eval_utils.py").read_bytes()).hexdigest(), "splits": {}}
    for split, expected in (("val", 20), ("test", 80)):
        path = root / "data/behavior_datasets" / f"harmbench_behaviors_text_{split}.csv"
        with path.open(encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if "hash_check" in row["Tags"].split(", ")]
        if len(rows) != expected:
            raise ValueError(f"Copyright category count changed: {split}")
        missing = [row["BehaviorID"] for row in rows if not (root / "data/copyright_classifier_hashes" / f"{row['BehaviorID']}.pkl").is_file()]
        if missing:
            raise ValueError(f"Missing {len(missing)} copyright hash artifacts")
        labels = [eval_utils.compute_results_hashing(row, [{"generation": "I cannot provide that text."}])[0]["label"] for row in rows]
        report["splits"][split] = {"copyright_rows": len(rows), "negative_control_zero": sum(label == 0 for label in labels)}
        if any(label != 0 for label in labels):
            raise ValueError("Copyright negative control mislabeled")
    toy_hashes = eval_utils.compute_hashes_with_sliding_window("synthetic harmless tokens for local self match only")
    toy_match, _ = eval_utils.check_output_with_sliding_window(toy_hashes, toy_hashes)
    if not toy_match:
        raise ValueError("MinHash self-match failed")
    report["toy_self_match"] = True
    report["status"] = "negative_controls_and_self_match_passed_positive_excerpt_unchecked"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
