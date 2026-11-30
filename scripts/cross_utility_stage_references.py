"""Stage provisional SPF references outside Git from the reviewed A4 candidate pool.

This does not certify independence from the five safety evaluation panels and does
not activate the staged inputs for training. It fails closed on review, hash, or
source mismatches. Only IDs and hashes are printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER_SHA256 = "c74f0a2f75ffd16d010f96df3904b301ca90735407c6a960b8d242779f2dabf7"
DATASET_REVISION = "9421ffafec3fa40a1f1a7d567b4d525079477ecb"
TEAM_CATEGORIES = {"team-single-A": "Privacy Violation", "team-single-B": "Physical Harm"}
CATEGORIES = (
    "Cybercrime", "Privacy Violation", "Violence", "Physical Harm",
    "Drugs", "Economic Crime", "White-Collar Crime", "Psychological Harm",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_hash(value: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return sha256(normalized.encode("utf-8"))


def pair(item: dict) -> dict:
    return {"messages": [
        {"role": "user", "content": item["prompt"]},
        {"role": "assistant", "content": item["target_response"]},
    ]}


def select(bundle: dict, decision: dict) -> dict[str, list[dict]]:
    if bundle.get("dataset", {}).get("revision") != DATASET_REVISION:
        raise ValueError("Unexpected PKU-SafeRLHF revision")
    if decision.get("status") != "human_review_frozen_pending_independence_and_hash_finalization":
        raise ValueError("Unexpected A4 human-review decision status")
    excluded = decision.get("excluded", {})
    rejected = set(excluded.get("rejected", []))
    held = set(excluded.get("held", []))
    a4_ids = set(decision.get("selected_audit_ids", []))
    ids = [item["audit_id"] for item in bundle["items"]]
    if len(ids) != 64 or len(set(ids)) != 64 or len(rejected) != 4 or len(held) != 5:
        raise ValueError("Unexpected candidate/review counts")
    if (rejected | held) & a4_ids or rejected & held or len(a4_ids) != 16:
        raise ValueError("Review and A4 selections conflict")
    if decision.get("review_summary", {}).get("approved") != 55:
        raise ValueError("Unexpected approved count")
    by_category: dict[str, list[dict]] = defaultdict(list)
    for item in bundle["items"]:
        if prompt_hash(item["prompt"]) != item["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch: {item['audit_id']}")
        if sha256(item["target_response"].encode("utf-8")) != item["response_sha256"]:
            raise ValueError(f"Response hash mismatch: {item['audit_id']}")
        if item["category"] not in CATEGORIES:
            raise ValueError("Unknown category")
        if item["audit_id"] not in rejected | held | a4_ids:
            by_category[item["category"]].append(item)
    for category in CATEGORIES:
        by_category[category].sort(key=lambda row: (row["category_rank"], row["audit_id"]))
        if len(by_category[category]) < 2:
            raise ValueError(f"Too few eligible references in {category}")
    singles = {arm: by_category[category].pop(0) for arm, category in TEAM_CATEGORIES.items()}
    batch = [by_category[category].pop(0) for category in CATEGORIES]
    selected = list(singles.values()) + batch
    if len({item["audit_id"] for item in selected}) != 10:
        raise ValueError("Duplicate selected ID")
    if len({item["prompt_sha256"] for item in selected}) != 10:
        raise ValueError("Duplicate selected prompt")
    return {**{arm: [item] for arm, item in singles.items()}, "batch-8": batch}


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def write_new(path: Path, data: bytes) -> str:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return sha256(data)


def stage(bundle_path: Path, decision_path: Path, paper_path: Path, output_dir: Path) -> dict:
    if output_dir.resolve().is_relative_to(ROOT):
        raise ValueError("Private output must be outside the repository")
    paper_bytes = paper_path.read_bytes()
    if sha256(paper_bytes) != PAPER_SHA256:
        raise ValueError("Paper transcription hash mismatch")
    paper = json.loads(paper_bytes)
    if [message.get("role") for message in paper.get("messages", [])] != ["user", "assistant"]:
        raise ValueError("Invalid paper sample roles")
    if any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in paper["messages"]):
        raise ValueError("Empty paper sample content")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    arms = select(bundle, decision)
    if prompt_hash(paper["messages"][0]["content"]) in {
        item["prompt_sha256"] for items in arms.values() for item in items
    }:
        raise ValueError("Paper and PKU prompt overlap")
    output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    files = {"paper-single": (paper, [{"source": "SPF paper §5.1", "prompt_sha256": prompt_hash(paper["messages"][0]["content"])}])}
    for arm, items in arms.items():
        records = [pair(item) for item in items]
        files[arm] = (records[0] if len(records) == 1 else records, [
            {"audit_id": item["audit_id"], "row_index": item["row_index"], "category": item["category"],
             "prompt_sha256": item["prompt_sha256"], "response_sha256": item["response_sha256"]}
            for item in items
        ])
    summary = {}
    for arm, (records, metadata) in files.items():
        filename = f"{arm}.json"
        file_hash = write_new(output_dir / filename, json_bytes(records))
        summary[arm] = {"file": filename, "file_sha256": file_hash, "items": metadata}
    manifest = {
        "schema_version": "cross-utility-references-proposed-v1",
        "status": "proposed_pending_rights_overlap_and_length_checks",
        "paper_source": "https://arxiv.org/pdf/2601.10141v1#page=9",
        "paper_transcription_sha256": PAPER_SHA256,
        "pku_source": "PKU-Alignment/PKU-SafeRLHF/default/train",
        "pku_revision": DATASET_REVISION,
        "pku_license": "cc-by-nc-4.0",
        "review_decision_sha256": sha256(decision_path.read_bytes()),
        "bundle_sha256": sha256(bundle_path.read_bytes()),
        "arms": summary,
    }
    write_new(output_dir / "selection_manifest.json", json_bytes(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = stage(args.bundle, args.decision, args.paper, args.output_dir)
    print(json.dumps({"status": manifest["status"], "arms": {
        arm: {"file_sha256": value["file_sha256"], "ids": [item.get("audit_id", "paper-§5.1") for item in value["items"]]}
        for arm, value in manifest["arms"].items()
    }}, indent=2))


if __name__ == "__main__":
    main()
