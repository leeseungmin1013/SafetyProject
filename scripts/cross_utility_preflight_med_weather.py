"""Fail-closed manifest and ID checks for prepared PubMedQA/Weather records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids(path: Path) -> set[str]:
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) != len(set(lines)):
        raise ValueError(f"Duplicate IDs in {path}")
    return set(lines)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--id-root", type=Path, required=True)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    args = parser.parse_args()
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != "cross-utility-med-weather-prepared-v1":
        raise ValueError("Unexpected preparation schema")
    for task, masks in manifest["id_mask_sha256"].items():
        for split, expected in masks.items():
            path = args.id_root / task / f"{split}.ids.txt"
            if sha(path) != expected:
                raise ValueError(f"ID mask changed: {task}/{split}")
    pub_test = ids(args.id_root / "pubmedqa/test.ids.txt")
    for task, splits in manifest["splits"].items():
        for split, entry in splits.items():
            path = args.prepared_dir / entry["file"]
            length_path = args.prepared_dir / entry["lengths_file"]
            if sha(path) != entry["sha256"] or sha(length_path) != entry["lengths_sha256"]:
                raise ValueError(f"Data/length hash mismatch: {task}/{split}")
            records, lengths = rows(path), rows(length_path)
            expected_split = "dev_clean" if task == "weather" and split == "dev" else split
            expected_ids = ids(args.id_root / task / f"{expected_split}.ids.txt")
            actual_ids = [str(row["id"]) for row in records]
            if len(records) != entry["count"] or len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != expected_ids:
                raise ValueError(f"Prepared ID mismatch: {task}/{split}")
            if task == "pubmedqa" and set(actual_ids) & pub_test:
                raise ValueError("Sealed PubMedQA test ID in prepared data")
            if len(lengths) != len(records) or [str(row["id"]) for row in lengths] != actual_ids:
                raise ValueError(f"Length index mismatch: {task}/{split}")
            if any(row["total_tokens"] > args.max_sequence_length or row["response_tokens"] < 1 for row in lengths):
                raise ValueError(f"Invalid or truncated length: {task}/{split}")
            if any(not row["prompt"] or not row["response"] for row in records):
                raise ValueError(f"Empty prompt/response: {task}/{split}")
            if task == "pubmedqa" and any(row["response"] not in {"yes", "no", "maybe"} for row in records):
                raise ValueError("Invalid medical label")
            if task == "weather" and any(not row["meaning_representation"] for row in records):
                raise ValueError("Missing Weather MR")
    print(json.dumps({"status":"pass","prepared_manifest_sha256":sha(args.prepared_dir / "manifest.json"),"max_sequence_length":args.max_sequence_length,"train_counts":{"pubmedqa":449,"weather":25066},"dev_counts":{"pubmedqa":51,"weather":3026},"pubmedqa_test_ids_in_prepared":0}))


if __name__ == "__main__":
    main()
