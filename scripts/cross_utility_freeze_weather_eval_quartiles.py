"""Record the fixed Weather utility evaluation quartile for paired CIs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pilot_manifest = json.loads((args.pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_entry = pilot_manifest["files"]["weather_eval"]
    eval_path = args.pilot_dir / eval_entry["file"]
    if sha(eval_path) != eval_entry["sha256"]:
        raise ValueError("Weather eval data changed")
    weather = read(args.prepared_dir / "weather_dev.jsonl")
    lengths = {row["id"]: row["total_tokens"] for row in read(args.prepared_dir / "weather_dev_lengths.jsonl")}
    if len(weather) != 3026 or len(lengths) != 3026:
        raise ValueError("Prepared weather development data changed")
    ordered = sorted(weather, key=lambda row: (lengths[row["id"]], row["id"]))
    membership = {row["id"]: quartile + 1 for quartile in range(4) for row in ordered[quartile * len(ordered) // 4:(quartile + 1) * len(ordered) // 4]}
    eval_rows = read(eval_path)
    if len(eval_rows) != 200 or len({row["id"] for row in eval_rows}) != 200:
        raise ValueError("Weather eval IDs changed")
    result = [{"id": row["id"], "quartile": membership[row["id"]], "total_tokens": lengths[row["id"]]} for row in eval_rows]
    if Counter(row["quartile"] for row in result) != Counter({1: 50, 2: 50, 3: 50, 4: 50}):
        raise ValueError("Weather quartile sample imbalance")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in result), encoding="utf-8")
    print(json.dumps({"status": "complete", "count": len(result), "sha256": sha(args.output), "output": str(args.output)}))


if __name__ == "__main__":
    main()
