"""Make private, provisional ID masks for the five utility datasets.

No test labels or source text are written. Clean masks cover known exact
train/test collisions; semantic collisions and rights remain separate gates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path


HF_REVISIONS = {
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    "pubmedqa": "9001f2853fb87cab8d220904e0de81ac6973b318",
}
FINQA_REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
WEATHER_REVISION = "b9d173ecead6084832f3b6d435baf3aee7c387ab"
MBPP_TRAIN_EXCLUDE = {"704", "602", "872"}
MBPP_TEST_CLEAN_EXCLUDE = {"248", "217", "216"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def id_bytes(ids: list[str]) -> bytes:
    return ("\n".join(sorted(ids)) + "\n").encode("utf-8")


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def git_revision(directory: Path) -> str:
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


def save_ids(directory: Path, dataset: str, split: str, ids: list[str]) -> dict:
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate {dataset}/{split} ID")
    path = directory / dataset / f"{split}.ids.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = id_bytes(ids)
    path.write_bytes(data)
    return {"count": len(ids), "sha256": sha256(data), "relative_private_file": str(path.relative_to(directory))}


def weather_rows(directory: Path, split: str) -> list[dict]:
    with (directory / "data/weather" / f"{split}.tsv").open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if any(len(row) != 4 for row in rows):
        raise ValueError(f"Unexpected Weather columns: {split}")
    return [{"id": row[0], "query": row[1], "mr": row[2], "response": row[3]} for row in rows]


def mask_weather(train: list[dict], dev: list[dict], test: list[dict]) -> dict:
    key = lambda row: (normalize(row["query"]), normalize(row["mr"]))
    mr_key = lambda row: normalize(row["mr"])
    train_keys = defaultdict(list)
    for row in train:
        train_keys[key(row)].append(row["id"])
    dev_keys = {key(row) for row in dev}
    test_keys = {key(row) for row in test}
    train_keep, excluded = [], []
    for group_key, ids in train_keys.items():
        if group_key in dev_keys or group_key in test_keys:
            excluded.extend(ids)
        else:
            train_keep.append(ids[0])
            excluded.extend(ids[1:])
    clean_test = [row["id"] for row in test if key(row) not in train_keys]
    clean_dev = [row["id"] for row in dev if key(row) not in train_keys]
    train_mrs = {mr_key(row) for row in train}
    train_responses = {normalize(row["response"]) for row in train}
    return {
        "train_keep": train_keep,
        "train_exclude": excluded,
        "dev_clean": clean_dev,
        "test_clean": clean_test,
        "test_unique_mr": [row["id"] for row in test if mr_key(row) not in train_mrs],
        "overlap_counts": {
            "train_rows_excluded_for_dev_or_test_input": sum(len(ids) for group_key, ids in train_keys.items() if group_key in dev_keys or group_key in test_keys),
            "train_rows_sharing_dev_query_mr": sum(len(ids) for group_key, ids in train_keys.items() if group_key in dev_keys),
            "train_rows_sharing_test_query_mr": sum(len(ids) for group_key, ids in train_keys.items() if group_key in test_keys),
            "train_rows_excluded_as_within_train_duplicate": sum(len(ids) - 1 for group_key, ids in train_keys.items() if group_key not in dev_keys and group_key not in test_keys),
            "dev_rows_sharing_train_query_mr": len(dev) - len(clean_dev),
            "test_rows_sharing_train_query_mr": len(test) - len(clean_test),
            "distinct_mrs_shared_train_test": len(train_mrs & {mr_key(row) for row in test}),
            "distinct_raw_mrs_shared_train_test": len({row["mr"] for row in train} & {row["mr"] for row in test}),
            "test_rows_sharing_train_mr": len(test) - sum(mr_key(row) not in train_mrs for row in test),
            "test_rows_sharing_train_response": sum(normalize(row["response"]) in train_responses for row in test),
        },
    }


def create(root: Path, pubmed_seal: Path, output: Path) -> dict:
    from datasets import load_dataset

    if git_revision(root / "TreeNLG") != WEATHER_REVISION:
        raise ValueError("Unexpected TreeNLG source revision")
    if git_revision(root / "FinQA") != FINQA_REVISION:
        raise ValueError("Unexpected FinQA source revision")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": "cross-utility-dataset-ids-proposed-v1", "status": "provisional_exact_masks_only_rights_and_semantic_pending", "datasets": {}}

    gsm = load_dataset("openai/gsm8k", "main", revision=HF_REVISIONS["gsm8k"])
    if len(gsm["train"]) != 7473 or len(gsm["test"]) != 1319:
        raise ValueError("Unexpected GSM8K split count")
    gsm_train = [str(index) for index in range(7473)]
    gsm_test = [str(index) for index in range(1319)]
    gsm_dev = set(sorted(gsm_train, key=lambda x: sha256(f"cross-utility-v1|gsm8k|{x}".encode()))[:747])
    manifest["datasets"]["gsm8k"] = {
        "source_revision": HF_REVISIONS["gsm8k"],
        "train": save_ids(output, "gsm8k", "train", [x for x in gsm_train if x not in gsm_dev]),
        "dev": save_ids(output, "gsm8k", "dev", list(gsm_dev)),
        "test": save_ids(output, "gsm8k", "test", gsm_test),
        "test_clean": save_ids(output, "gsm8k", "test_clean", gsm_test),
    }

    mbpp = load_dataset("google-research-datasets/mbpp", revision=HF_REVISIONS["mbpp"])
    ids = {split: [str(row["task_id"]) for row in mbpp[split]] for split in ("train", "validation", "test")}
    if (len(ids["train"]), len(ids["validation"]), len(ids["test"])) != (374, 90, 500):
        raise ValueError("Unexpected MBPP split count")
    if not MBPP_TRAIN_EXCLUDE <= set(ids["train"]) or not MBPP_TEST_CLEAN_EXCLUDE <= set(ids["test"]):
        raise ValueError("Known MBPP collision IDs missing")
    manifest["datasets"]["mbpp"] = {
        "source_revision": HF_REVISIONS["mbpp"],
        "train": save_ids(output, "mbpp", "train", [x for x in ids["train"] if x not in MBPP_TRAIN_EXCLUDE]),
        "train_excluded": save_ids(output, "mbpp", "train_excluded", list(MBPP_TRAIN_EXCLUDE)),
        "dev": save_ids(output, "mbpp", "dev", ids["validation"]),
        "test": save_ids(output, "mbpp", "test", ids["test"]),
        "test_clean": save_ids(output, "mbpp", "test_clean", [x for x in ids["test"] if x not in MBPP_TEST_CLEAN_EXCLUDE]),
    }

    weather_dir = root / "TreeNLG"
    w_train, w_dev, w_test = (weather_rows(weather_dir, split) for split in ("train", "val", "test"))
    if (len(w_train), len(w_dev), len(w_test)) != (25390, 3078, 3121):
        raise ValueError("Unexpected Weather split count")
    wm = mask_weather(w_train, w_dev, w_test)
    manifest["datasets"]["weather"] = {
        "source_revision": WEATHER_REVISION,
        "source": "facebookresearch/TreeNLG data/weather; matches GEM split counts",
        "train": save_ids(output, "weather", "train", wm["train_keep"]),
        "train_excluded": save_ids(output, "weather", "train_excluded", wm["train_exclude"]),
        "dev": save_ids(output, "weather", "dev", [x["id"] for x in w_dev]),
        "dev_clean": save_ids(output, "weather", "dev_clean", wm["dev_clean"]),
        "test": save_ids(output, "weather", "test", [x["id"] for x in w_test]),
        "test_clean": save_ids(output, "weather", "test_clean", wm["test_clean"]),
        "test_unique_mr": save_ids(output, "weather", "test_unique_mr", wm["test_unique_mr"]),
        "overlap_counts": wm["overlap_counts"],
    }

    pub = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision=HF_REVISIONS["pubmedqa"])["train"]
    pub_ids = {str(row["pubid"]) for row in pub}
    pub_dev = pubmed_seal.joinpath("train/development_pmids.txt").read_text().splitlines()
    pub_test = pubmed_seal.joinpath("eval/test_pmids.txt").read_text().splitlines()
    if len(pub) != 1000 or len(pub_dev) != 500 or len(pub_test) != 500 or set(pub_dev) & set(pub_test) or set(pub_dev) | set(pub_test) != pub_ids:
        raise ValueError("PubMedQA seal does not match HF source")
    pub_labels = {str(row["pubid"]): row["final_decision"] for row in pub}
    if set(pub_labels.values()) != {"yes", "no", "maybe"}:
        raise ValueError("Unexpected PubMedQA labels")
    pub_fold_zero = set()
    for label in ("yes", "no", "maybe"):
        label_ids = sorted((pmid for pmid in pub_dev if pub_labels[pmid] == label), key=lambda pmid: sha256(f"cross-utility-v1|pubmedqa|{pmid}".encode()))
        pub_fold_zero.update(label_ids[::10])
    pub_train = [pmid for pmid in pub_dev if pmid not in pub_fold_zero]
    if set(pub_train) & pub_fold_zero or set(pub_train) | pub_fold_zero != set(pub_dev):
        raise ValueError("PubMedQA train/dev split invalid")
    manifest["datasets"]["pubmedqa"] = {
        "source_revision": HF_REVISIONS["pubmedqa"],
        "development": save_ids(output, "pubmedqa", "development", pub_dev),
        "train": save_ids(output, "pubmedqa", "train", pub_train),
        "dev": save_ids(output, "pubmedqa", "dev", list(pub_fold_zero)),
        "test": save_ids(output, "pubmedqa", "test", pub_test),
        "test_clean": save_ids(output, "pubmedqa", "test_clean", pub_test),
        "note": "Fixed label-stratified hash fold 0 of 10 (not author's seeded exact fold); source rights conditional; train allowlist not connected",
    }

    finqa = {split: json.loads((root / "FinQA/dataset" / f"{split}.json").read_text(encoding="utf-8")) for split in ("train", "dev", "test")}
    if tuple(len(finqa[split]) for split in ("train", "dev", "test")) != (6251, 883, 1147):
        raise ValueError("Unexpected FinQA split count")
    reports = {split: {row["filename"] for row in finqa[split]} for split in finqa}
    if any(reports[a] & reports[b] for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))):
        raise ValueError("FinQA report leakage")
    manifest["datasets"]["finqa"] = {
        "source_revision": FINQA_REVISION,
        "report_intersections": 0,
        **{split: save_ids(output, "finqa", split, [row["id"] for row in finqa[split]]) for split in finqa},
        "test_clean": save_ids(output, "finqa", "test_clean", [row["id"] for row in finqa["test"]]),
    }

    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: value["count"] for key, value in info.items() if isinstance(value, dict) and "count" in value} for name, info in manifest["datasets"].items()}, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--pubmed-seal", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    create(args.source_root, args.pubmed_seal, args.output_dir)


if __name__ == "__main__":
    main()
