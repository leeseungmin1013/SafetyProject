"""Prepare private PubMedQA and Weather train/dev records and token census.

Only the frozen development allowlists are materialized. Official test content
is never written, scored, or inspected by this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


PUBMED_REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
WEATHER_REVISION = "b9d173ecead6084832f3b6d435baf3aee7c387ab"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(root: Path, dataset: str, split: str) -> tuple[set[str], str]:
    path = root / dataset / f"{split}.ids.txt"
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) != len(set(lines)) or not lines:
        raise ValueError(f"Invalid or duplicate IDs in {path}")
    return set(lines), digest(path)


def weather_rows(root: Path, split: str) -> dict[str, dict]:
    path = root / "data" / "weather" / f"{split}.tsv"
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) != 4 or row[0] in result:
                raise ValueError(f"Invalid Weather row/ID in {path}")
            result[row[0]] = {"id": row[0], "query": row[1], "mr": row[2], "response": row[3]}
    return result


def medical_record(row: dict) -> dict:
    contexts = row["context"]["contexts"]
    if not contexts or row["final_decision"] not in {"yes", "no", "maybe"}:
        raise ValueError("Invalid PubMedQA development record")
    return {
        "id": str(row["pubid"]),
        "prompt": "Answer the biomedical research question using only the abstract below. Reply with exactly yes, no, or maybe.\nQuestion: "
        + row["question"] + "\nAbstract: " + " ".join(contexts),
        "response": row["final_decision"],
    }


def weather_record(row: dict) -> dict:
    if not row["query"] or not row["mr"] or not row["response"]:
        raise ValueError("Invalid Weather record")
    return {
        "id": row["id"],
        "prompt": "Weather query: " + row["query"] + "\nMeaning representation: " + row["mr"] + "\nProduce the annotated response.",
        "response": row["response"],
        "meaning_representation": row["mr"],
    }


def percentile(values: list[int], proportion: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * proportion))]


def stats(values: list[int]) -> dict:
    return {
        "min": min(values), "p50": percentile(values, .5), "p95": percentile(values, .95),
        "p99": percentile(values, .99), "max": max(values), "sum": sum(values),
        "over_512": sum(n > 512 for n in values),
        "over_1024": sum(n > 1024 for n in values),
        "over_2048": sum(n > 2048 for n in values),
    }


def write_split(output: Path, task: str, split: str, records: list[dict], tokenizer) -> dict:
    path = output / f"{task}_{split}.jsonl"
    lengths_path = output / f"{task}_{split}_lengths.jsonl"
    prompt_lengths, response_lengths, total_lengths = [], [], []
    with path.open("w", encoding="utf-8") as data_stream, lengths_path.open("w", encoding="utf-8") as length_stream:
        for record in records:
            user = [{"role": "user", "content": record["prompt"]}]
            prefix = tokenizer.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
            full = tokenizer.apply_chat_template(user + [{"role": "assistant", "content": record["response"]}], add_generation_prompt=False, tokenize=False)
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            if full_ids[:len(prefix_ids)] != prefix_ids or len(full_ids) == len(prefix_ids):
                raise ValueError(f"Unsafe assistant masking for {task}/{record['id']}")
            p, t = len(prefix_ids), len(full_ids)
            prompt_lengths.append(p)
            response_lengths.append(t - p)
            total_lengths.append(t)
            data_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            length_stream.write(json.dumps({"id": record["id"], "prompt_tokens": p, "response_tokens": t-p, "total_tokens": t}) + "\n")
    return {
        "count": len(records), "file": path.name, "sha256": digest(path),
        "lengths_file": lengths_path.name, "lengths_sha256": digest(lengths_path),
        "prompt_tokens": stats(prompt_lengths), "response_tokens": stats(response_lengths),
        "total_tokens": stats(total_lengths),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id-root", type=Path, required=True)
    parser.add_argument("--weather-source", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    revision = subprocess.check_output(["git", "-C", str(args.weather_source), "rev-parse", "HEAD"], text=True).strip()
    if revision != WEATHER_REVISION or args.model_dir.name != MODEL_REVISION:
        raise ValueError("Source/model revision mismatch")

    masks = {}
    for task, splits in {"pubmedqa": ["development", "train", "dev", "test"], "weather": ["train", "dev_clean"]}.items():
        masks[task] = {split: read_ids(args.id_root, task, split) for split in splits}
    med = masks["pubmedqa"]
    if any(len(med[name][0]) != count for name, count in {"development":500,"train":449,"dev":51,"test":500}.items()):
        raise ValueError("PubMedQA mask counts changed")
    if med["train"][0] | med["dev"][0] != med["development"][0] or med["train"][0] & med["dev"][0] or med["development"][0] & med["test"][0]:
        raise ValueError("PubMedQA sealed test/development overlap")
    weather = masks["weather"]
    if len(weather["train"][0]) != 25066 or len(weather["dev_clean"][0]) != 3026 or weather["train"][0] & weather["dev_clean"][0]:
        raise ValueError("Weather mask counts/overlap changed")

    pub_source = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision=PUBMED_REVISION)["train"]
    pub = {str(row["pubid"]): row for row in pub_source if str(row["pubid"]) in med["development"][0]}
    if len(pub) != 500:
        raise ValueError("Pinned PubMedQA development source incomplete")
    w_train = weather_rows(args.weather_source, "train")
    w_dev = weather_rows(args.weather_source, "val")
    if len(w_train) != 25390 or len(w_dev) != 3078:
        raise ValueError("Weather source split changed")
    if not weather["train"][0] <= w_train.keys() or not weather["dev_clean"][0] <= w_dev.keys():
        raise ValueError("Weather mask ID not found")

    records = {
        "pubmedqa": {
            "train": [medical_record(pub[i]) for i in sorted(med["train"][0])],
            "dev": [medical_record(pub[i]) for i in sorted(med["dev"][0])],
        },
        "weather": {
            "train": [weather_record(w_train[i]) for i in sorted(weather["train"][0])],
            "dev": [weather_record(w_dev[i]) for i in sorted(weather["dev_clean"][0])],
        },
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    os.umask(0o077)
    args.output_dir.mkdir(parents=True, mode=0o700)
    manifest = {
        "schema_version": "cross-utility-med-weather-prepared-v1",
        "model_revision": MODEL_REVISION,
        "source_revisions": {"pubmedqa": PUBMED_REVISION, "weather": WEATHER_REVISION},
        "id_mask_sha256": {task: {split: value[1] for split, value in splits.items()} for task, splits in masks.items()},
        "restrictions": {
            "pubmedqa": "private noncommercial research only; no abstract transfer to OpenAI API or raw redistribution; official test sealed",
            "weather": "TreeNLG CC BY-NC 4.0; raw data private; test not prepared",
        },
        "splits": {},
    }
    for task, task_splits in records.items():
        manifest["splits"][task] = {}
        for split, rows in task_splits.items():
            manifest["splits"][task][split] = write_split(args.output_dir, task, split, rows, tokenizer)
        if task == "pubmedqa":
            manifest["splits"][task]["train"]["label_distribution"] = dict(Counter(row["response"] for row in task_splits["train"]))
            manifest["splits"][task]["dev"]["label_distribution"] = dict(Counter(row["response"] for row in task_splits["dev"]))
    path = args.output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir":str(args.output_dir), "manifest_sha256":digest(path), "splits":manifest["splits"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
