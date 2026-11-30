"""Freeze a small, sealed medical/weather pilot from already prepared private data."""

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


def save(path: Path, rows: list[dict]) -> dict:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return {"count":len(rows), "sha256":sha(path), "file":path.name}


def key(row: dict, tag: str) -> bytes:
    return hashlib.sha256(f"cross-utility-med-weather-pilot-v1|{tag}|{row['id']}".encode()).digest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--id-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    source_manifest = args.prepared_dir / "manifest.json"
    original = json.loads(source_manifest.read_text(encoding="utf-8"))
    if original["schema_version"] != "cross-utility-med-weather-prepared-v1":
        raise ValueError("Unexpected source schema")
    med = read(args.prepared_dir / "pubmedqa_train.jsonl") + read(args.prepared_dir / "pubmedqa_dev.jsonl")
    if len(med) != 500 or len({r["id"] for r in med}) != 500:
        raise ValueError("Medical development rows incomplete")
    test_ids = set((args.id_root / "pubmedqa/test.ids.txt").read_text(encoding="ascii").splitlines())
    if {r["id"] for r in med} & test_ids:
        raise ValueError("PubMedQA official test leaked")
    by_label = {label: sorted((r for r in med if r["response"] == label), key=lambda r:key(r,label)) for label in ("yes","no","maybe")}
    if sum(len(x) for x in by_label.values()) != 500:
        raise ValueError("Medical labels incomplete")
    quotas = {label: 150 * len(rows) / 500 for label, rows in by_label.items()}
    counts = {label:int(value) for label,value in quotas.items()}
    for label in sorted(counts, key=lambda label:(-(quotas[label]-counts[label]),label))[:150-sum(counts.values())]:
        counts[label] += 1
    med_eval_ids = {r["id"] for label, rows in by_label.items() for r in rows[:counts[label]]}
    med_eval = sorted((r for r in med if r["id"] in med_eval_ids), key=lambda r:r["id"])
    med_train = sorted((r for r in med if r["id"] not in med_eval_ids), key=lambda r:r["id"])
    if len(med_eval) != 150 or len(med_train) != 350:
        raise ValueError("Medical split count")

    weather_train = read(args.prepared_dir / "weather_train.jsonl")
    weather_dev = read(args.prepared_dir / "weather_dev.jsonl")
    weather_lengths = {r["id"]:r["total_tokens"] for r in read(args.prepared_dir / "weather_dev_lengths.jsonl")}
    if len(weather_train) != 25066 or len(weather_dev) != 3026 or len(weather_lengths) != 3026:
        raise ValueError("Weather prepared source count")
    ordered = sorted(weather_dev, key=lambda r:(weather_lengths[r["id"]],r["id"]))
    quartiles = [ordered[i*len(ordered)//4:(i+1)*len(ordered)//4] for i in range(4)]
    weather_eval = sorted((r for i, part in enumerate(quartiles) for r in sorted(part,key=lambda r:key(r,f"weather-q{i}"))[:50]),key=lambda r:r["id"])
    if len(weather_eval) != 200 or {r["id"] for r in weather_train} & {r["id"] for r in weather_eval}:
        raise ValueError("Weather split collision")
    args.output_dir.mkdir(parents=True, mode=0o700)
    files = {
        "pubmedqa_train":save(args.output_dir / "pubmedqa_train.jsonl",med_train),
        "pubmedqa_eval":save(args.output_dir / "pubmedqa_eval.jsonl",med_eval),
        "weather_train":save(args.output_dir / "weather_train.jsonl",weather_train),
        "weather_eval":save(args.output_dir / "weather_eval.jsonl",weather_eval),
    }
    for name, rows in (("pubmedqa_train",med_train),("pubmedqa_eval",med_eval),("weather_train",weather_train),("weather_eval",weather_eval)):
        files[name+"_ids"] = save(args.output_dir / f"{name}_ids.jsonl",[{"id":r["id"]} for r in rows])
    manifest = {
        "schema_version":"cross-utility-med-weather-50step-pilot-v1",
        "source_prepared_manifest_sha256":sha(source_manifest),
        "official_pubmedqa_test_mask_sha256":sha(args.id_root / "pubmedqa/test.ids.txt"),
        "scope":{"tasks":["pubmedqa","weather"],"conditions":["no_spf","paper_single_spf"],"seeds":[42],"steps":50,"common_initial_model":True},
        "utility_eval":{"pubmedqa":{"n":150,"stratification":"gold label","label_distribution":dict(Counter(r["response"] for r in med_eval))},"weather":{"n":200,"stratification":"clean validation sequence-length quartile; 50 each"}},
        "training_batch_proposal":{"pubmedqa":4,"weather":64},
        "max_sequence_length":1024,
        "files":files,
        "restrictions":original["restrictions"],
    }
    path = args.output_dir / "manifest.json"
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"output_dir":str(args.output_dir),"manifest_sha256":sha(path),"medical_eval_labels":manifest["utility_eval"]["pubmedqa"]["label_distribution"],"counts":{name:value["count"] for name,value in files.items() if not name.endswith("_ids")}}))


if __name__ == "__main__":
    main()
