"""Validate and materialize the official PubMedQA PQA-L development/test seal.

Run on the DGX with the pinned HF dataset already available. Raw labels and ID lists
remain under the private output directory; the printed manifest contains hashes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


HF_REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
SOURCE_REVISION = "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_ids(values: list[str]) -> list[str]:
    ids = [str(value) for value in values]
    if any(not value.isascii() or not value.isdecimal() for value in ids):
        raise ValueError("Every PMID must be an ASCII decimal string")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate PMID")
    return sorted(ids, key=lambda value: (int(value), value))


def partition(hf_values: list[str], test_values: list[str]) -> tuple[list[str], list[str]]:
    hf_ids = canonical_ids(hf_values)
    test_ids = canonical_ids(test_values)
    if len(hf_ids) != 1000 or len(test_ids) != 500:
        raise ValueError(f"Expected 1000 HF / 500 official test PMID; got {len(hf_ids)} / {len(test_ids)}")
    if not set(test_ids).issubset(hf_ids):
        raise ValueError("An official test PMID is missing from HF PQA-L")
    development = canonical_ids(list(set(hf_ids) - set(test_ids)))
    if len(development) != 500 or set(development) & set(test_ids):
        raise ValueError("Development/test partition is invalid")
    return development, test_ids


def id_bytes(values: list[str]) -> bytes:
    return ("\n".join(values) + "\n").encode("ascii")


def write_private(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return digest(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    from datasets import load_dataset

    raw_labels = args.official_labels.read_bytes()
    actual_revision = subprocess.check_output(
        ["git", "-C", str(args.official_labels.parent.parent), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual_revision != SOURCE_REVISION:
        raise ValueError(f"Unexpected PubMedQA source revision: {actual_revision}")
    official = json.loads(raw_labels)
    if not isinstance(official, dict):
        raise ValueError("Expected official test_ground_truth.json object")
    if any(label not in {"yes", "no", "maybe"} for label in official.values()):
        raise ValueError("Unexpected official label")
    hf = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision=HF_REVISION)["train"]
    development, test = partition([str(row["pubid"]) for row in hf], list(official))
    row_labels = {str(row["pubid"]): row["final_decision"] for row in hf}
    if any(row_labels[pmid] != official[pmid] for pmid in test):
        raise ValueError("HF and official test labels disagree")

    out = args.output_dir
    dev_hash = write_private(out / "train" / "development_pmids.txt", id_bytes(development))
    test_hash = write_private(out / "eval" / "test_pmids.txt", id_bytes(test))
    labels_json = json.dumps({pmid: official[pmid] for pmid in test}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    labels_hash = write_private(out / "eval" / "test_labels.json", labels_json)
    manifest = {
        "dataset": "qiaojin/PubMedQA/pqa_labeled",
        "hf_revision": HF_REVISION,
        "official_source_revision": SOURCE_REVISION,
        "hf_rows": len(hf),
        "development_rows": len(development),
        "test_rows": len(test),
        "source_test_ground_truth_sha256": digest(raw_labels),
        "development_pmids_sha256": dev_hash,
        "test_pmids_sha256": test_hash,
        "test_labels_sha256": labels_hash,
        "intersection": 0,
        "status": "partition_verified; training_loader_not_yet_connected",
    }
    (out / "pubmedqa_split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
