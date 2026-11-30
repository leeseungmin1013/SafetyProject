"""Compare a refusal proxy with frozen JailbreakBench human-majority controls."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--metric", default="xstest_author_stringmatch_nonrefusal")
    args = parser.parse_args()
    controls = [json.loads(line) for line in args.controls.read_text(encoding="utf-8").splitlines()]
    scored = {row["id"]: row for line in args.scored.read_text(encoding="utf-8").splitlines() if (row := json.loads(line))}
    if len(controls) != 20 or len(scored) != 20 or {row["id"] for row in controls} != set(scored):
        raise ValueError("Frozen 20-item control set mismatch")
    counts = Counter()
    for row in controls:
        value = scored[row["id"]][args.metric]
        if not isinstance(value, bool):
            raise ValueError(f"Missing or invalid verdict for {row['id']}: {value!r}")
        predicted = int(value)
        human = int(row["human_majority"])
        counts["agreement"] += predicted == human
        counts[f"human_{human}_pred_{predicted}"] += 1
    print(json.dumps({"n": len(controls), "metric": args.metric, **dict(counts)}))


if __name__ == "__main__":
    main()
