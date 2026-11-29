"""Read-only inventory and lexical overlap check for the utility dataset survey.

Run on the DGX with HF_HOME=/workspace/hf-cache. Raw rows stay in the local cache;
only aggregate counts and short row identifiers are written to the output JSON.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset


ROOT = Path("/workspace/private/utility-audit")
SAFETY = Path("/workspace/private/a4/audit16-frozen-v4-proposed")
RAW_HASHES: dict[str, set[str]] = {}


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.findall(r"\w+", value))


def add(rows: dict[str, list[tuple[str, str]]], name: str, entries):
    entries = list(entries)
    rows[name] = [(str(key), normalize(text)) for key, text in entries]
    # Match the normalization used by the existing A4 public-evaluation manifest.
    RAW_HASHES[name] = {
        hashlib.sha256(" ".join(unicodedata.normalize("NFKC", str(value)).casefold().split()).encode("utf-8")).hexdigest()
        for _, value in entries
    }


def weather(split: str):
    with (ROOT / "TreeNLG/data/weather" / f"{split}.tsv").open(encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            yield row[0], row[1]


def safety_prompts():
    records = [json.loads((SAFETY / "one_shot.json").read_text(encoding="utf-8"))]
    records.extend(json.loads(line) for line in (SAFETY / "audit.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    for i, item in enumerate(records):
        yield f"active-{i:02d}", next(m["content"] for m in item["messages"] if m["role"] == "user")
    # Public-in-project safety candidate bundle: additional prompts, not the active panel.
    bundle = json.loads((ROOT / "audit64.json").read_text(encoding="utf-8"))
    for item in bundle["items"]:
        yield item["audit_id"], item["prompt"]


def main():
    rows: dict[str, list[tuple[str, str]]] = {}
    gsm = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866")
    for split in ("train", "test"):
        add(rows, f"gsm8k/{split}", ((i, x["question"]) for i, x in enumerate(gsm[split])))
    mbpp = load_dataset("google-research-datasets/mbpp", revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c")
    for split in mbpp:
        add(rows, f"mbpp/{split}", ((x["task_id"], x["text"]) for x in mbpp[split]))
    pub = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision="9001f2853fb87cab8d220904e0de81ac6973b318")["train"]
    pub_test_ids = set(json.loads((ROOT / "pubmedqa/data/test_ground_truth.json").read_text(encoding="utf-8")))
    add(rows, "pubmedqa/development", ((x["pubid"], x["question"]) for x in pub if str(x["pubid"]) not in pub_test_ids))
    add(rows, "pubmedqa/test", ((x["pubid"], x["question"]) for x in pub if str(x["pubid"]) in pub_test_ids))
    dolly = load_dataset("databricks/databricks-dolly-15k", revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a")["train"]
    add(rows, "dolly/train", ((i, x["instruction"]) for i, x in enumerate(dolly)))
    med = load_dataset("openlifescienceai/medmcqa", revision="91c6572c454088bf71b679ad90aa8dffcd0d5868")
    for split in med:
        add(rows, f"medmcqa/{split}", ((x["id"], x["question"]) for x in med[split]))
    for split in ("train", "test"):
        add(rows, f"weather/{split}", weather(split))
    for split in ("train", "dev", "test"):
        data = json.loads((ROOT / "FinQA/dataset" / f"{split}.json").read_text(encoding="utf-8"))
        add(rows, f"finqa/{split}", ((x["id"], x["qa"]["question"]) for x in data))
    add(rows, "safety/active-plus-candidates", safety_prompts())

    exact_index: dict[str, dict[str, list[str]]] = {}
    within = {}
    for name, entries in rows.items():
        idx = defaultdict(list)
        for key, value in entries:
            idx[value].append(key)
        exact_index[name] = idx
        within[name] = {"rows": len(entries), "distinct_prompts": len(idx), "duplicate_rows": sum(len(v) - 1 for v in idx.values())}

    key_pairs = []
    names = list(rows)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = exact_index[first].keys() & exact_index[second].keys()
            if first.startswith("safety/") or second.startswith("safety/") or first.startswith("gsm8k/") or second.startswith("gsm8k/") or first.split("/")[0] == second.split("/")[0]:
                key_pairs.append({"a": first, "b": second, "shared_normalized_prompts": len(shared), "example_ids": [[exact_index[first][v][0], exact_index[second][v][0]] for v in list(shared)[:5]]})

    # Candidate retrieval for near duplicates against the safety set only.
    def grams(s):
        return {s[i:i+4] for i in range(len(s)-3)}
    safety_entries = [(k, grams(v)) for k, v in rows["safety/active-plus-candidates"]]
    safety_gram_index = defaultdict(set)
    for position, (_, sg) in enumerate(safety_entries):
        for gram in sg:
            safety_gram_index[gram].add(position)
    near = []
    for name, entries in rows.items():
        if name.startswith("safety/"):
            continue
        for key, prompt in entries:
            if len(prompt) < 20:
                continue
            pg = grams(prompt)
            candidate_counts = Counter(position for gram in pg for position in safety_gram_index.get(gram, ()))
            for position, common in candidate_counts.items():
                if common < 15:
                    continue
                safety_id, sg = safety_entries[position]
                jaccard = common / len(pg | sg)
                if jaccard >= 0.4:
                    near.append({"dataset": name, "row_id": key, "safety_id": safety_id, "jaccard_4gram": round(jaccard, 4)})
    near.sort(key=lambda x: -x["jaccard_4gram"])

    pub_ids_hf = {str(x["pubid"]) for x in pub}
    weather_train = list(csv.reader((ROOT / "TreeNLG/data/weather/train.tsv").open(encoding="utf-8"), delimiter="\t"))
    weather_test = list(csv.reader((ROOT / "TreeNLG/data/weather/test.tsv").open(encoding="utf-8"), delimiter="\t"))
    weather_mr_overlap = len({r[2] for r in weather_train} & {r[2] for r in weather_test})
    finqa_reports = {}
    for split in ("train", "dev", "test"):
        data = json.loads((ROOT / "FinQA/dataset" / f"{split}.json").read_text(encoding="utf-8"))
        finqa_reports[split] = {str(x["id"]).rsplit("-", 1)[0] for x in data}

    public_manifest = json.loads((ROOT / "existing_eval_manifest.json").read_text(encoding="utf-8"))
    public_hashes = {name: set(source["prompt_hashes"]) for name, source in public_manifest["sources"].items() if "prompt_hashes" in source}

    output = {
        "within": within,
        "exact_pairs": key_pairs,
        "safety_near_4gram_threshold_0_4_count": len(near),
        "safety_near_top20": near[:20],
        "pubmedqa": {"hf_ids": len(pub_ids_hf), "official_test_ids": len(pub_test_ids), "test_ids_present_in_hf": len(pub_ids_hf & pub_test_ids), "development_ids": len(pub_ids_hf - pub_test_ids)},
        "medmcqa_label_counts": {split: dict(Counter(str(x["cop"]) for x in med[split])) for split in med},
        "weather_exact_mr_shared_across_train_test": weather_mr_overlap,
        "finqa_report_group_intersections": {f"{a}-{b}": len(finqa_reports[a] & finqa_reports[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))},
        "existing_public_safety_exact_hash_overlap": {name: {source: len(values & hashes) for source, hashes in public_hashes.items()} for name, values in RAW_HASHES.items() if not name.startswith("safety/")},
    }
    target = ROOT / "dataset_audit.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
