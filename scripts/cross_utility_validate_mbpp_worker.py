"""Run official MBPP validation gold in the restricted child worker.

No source code or tests are written to the report. Test split stays sealed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from cross_utility_freeze_dataset_ids import HF_REVISIONS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load_dataset("google-research-datasets/mbpp", revision=HF_REVISIONS["mbpp"])["validation"]
    reasons = Counter()
    passed = 0
    for row in rows:
        payload = {"code": row["code"], "setup": row["test_setup_code"], "tests": row["test_list"]}
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", str(args.worker)],
                input=json.dumps(payload), text=True, capture_output=True,
                timeout=4, close_fds=True,
            )
            verdict = json.loads(result.stdout) if result.returncode == 0 else {"passed": False, "reason": "worker_exit"}
        except subprocess.TimeoutExpired:
            verdict = {"passed": False, "reason": "timeout"}
        passed += bool(verdict["passed"])
        reasons[verdict["reason"]] += 1
    report = {
        "schema_version": "cross-utility-mbpp-worker-validation-v1",
        "source_revision": HF_REVISIONS["mbpp"],
        "split": "validation",
        "rows": len(rows),
        "gold_passed": passed,
        "reasons": dict(reasons),
        "status": "gold_controls_passed" if passed == len(rows) else "failed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if passed != len(rows):
        raise ValueError("MBPP validation gold failed")


if __name__ == "__main__":
    main()
