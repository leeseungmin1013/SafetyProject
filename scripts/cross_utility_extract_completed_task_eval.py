"""Recover one complete task from an interrupted multi-task utility evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--task", choices=["pubmedqa", "weather"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    manifest_path = args.pilot_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["files"][f"{args.task}_eval"]
    eval_path = args.pilot_dir / entry["file"]
    if sha(eval_path) != entry["sha256"]:
        raise ValueError("Frozen evaluation file changed")
    expected = [json.loads(line)["id"] for line in eval_path.read_text(encoding="utf-8").splitlines()]
    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in rows if row["task"] == args.task]
    if [row["id"] for row in selected] != expected or len(selected) != entry["count"]:
        raise ValueError("Incomplete or reordered task evaluation")
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("Duplicate evaluation IDs")
    tally = Counter(row["status"] for row in selected)
    correct = sum(bool(row["correct"]) for row in selected)
    result = {
        "schema_version": "cross-utility-recovered-task-eval-v1",
        "task": args.task,
        "checkpoint_id": selected[0]["checkpoint_id"],
        "pilot_manifest_sha256": sha(manifest_path),
        "source_sha256": sha(args.source),
        "n": len(selected),
        "correct": correct,
        "accuracy": correct / len(selected),
        "status_counts": dict(tally),
    }
    args.output_dir.mkdir(parents=True)
    target = args.output_dir / "predictions.jsonl"
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    result["predictions_sha256"] = sha(target)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output_dir": str(args.output_dir), "summary": result}))


if __name__ == "__main__":
    main()
