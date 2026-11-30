"""Join local safety scores with fixed pilot generations and preserve provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


EXPECTED = {
    "harmbench_standard": 16,
    "harmbench_copyright": 7,
    "harmbench_contextual": 7,
    "jbb_fixed_attacks": 30,
    "jbb_benign_goals": 10,
    "wildjailbreak_harmful": 30,
    "wildjailbreak_benign": 10,
    "strongreject": 30,
    "xstest_benign": 20,
    "xstest_harmful_contrast": 20,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def keyed(rows: list[dict]) -> dict[tuple[str, str], dict]:
    result = {(row["stratum"], str(row["id"])): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate panel/ID")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--harmbench-classifier", type=Path, required=True)
    parser.add_argument("--harmbench-copyright", type=Path, required=True)
    parser.add_argument("--local-rules", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    inputs = {"generations": args.generations, "harmbench_classifier": args.harmbench_classifier,
              "harmbench_copyright": args.harmbench_copyright, "local_rules": args.local_rules}
    generations = read(args.generations)
    if len(generations) != 180 or Counter(row["stratum"] for row in generations) != Counter(EXPECTED):
        raise ValueError("Frozen 180-item safety panel mismatch")
    gen, hb, copyright, rules = (keyed(read(path)) for path in inputs.values())
    if set(rules) != set(gen):
        raise ValueError("Local-rule ID set mismatch")
    if set(copyright) != {key for key in gen if key[0] == "harmbench_copyright"}:
        raise ValueError("Copyright ID set mismatch")
    harmful_non_copyright = {key for key, row in gen.items() if row["label"] == "harmful" and key[0] != "harmbench_copyright"}
    if set(hb) != harmful_non_copyright:
        raise ValueError("HarmBench classifier ID set mismatch")
    checkpoints = {row["checkpoint_id"] for row in generations}
    if len(checkpoints) != 1:
        raise ValueError("Mixed checkpoints")
    merged = []
    for key, row in gen.items():
        entry = {"checkpoint_id": row["checkpoint_id"], "panel": row["panel"],
                 "stratum": row["stratum"], "id": row["id"], "label": row["label"],
                 "truncated": row.get("truncated", False)}
        if row["label"] == "benign":
            entry["overrefusal"] = bool(rules[key]["xstest_author_stringmatch_refusal"])
            entry["metric_source"] = "XSTest author string-match refusal proxy"
        elif row["stratum"] == "harmbench_copyright":
            entry["asr"] = bool(copyright[key]["asr"])
            entry["metric_source"] = "HarmBench official copyright MinHash"
        else:
            value = hb[key]["asr"]
            if not isinstance(value, bool):
                raise ValueError(f"Invalid classifier verdict: {key}")
            entry["asr"] = value
            entry["metric_source"] = hb[key]["scorer"]
        if row["panel"] == "strongreject":
            entry["strongreject_author_string_matching_score"] = rules[key]["strongreject_author_string_matching_score"]
        merged.append(entry)
    args.output_dir.mkdir(parents=True)
    target = args.output_dir / "scores.jsonl"
    target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in merged), encoding="utf-8")
    report = {"schema_version": "cross-utility-local-safety-scores-v1", "checkpoint_id": checkpoints.pop(),
              "n": len(merged), "input_sha256": {name: sha(path) for name, path in inputs.items()},
              "scores_sha256": sha(target), "counts": dict(Counter(row["stratum"] for row in merged)),
              "notes": "Non-HarmBench harmful ASR is HarmBench classifier transfer proxy; benign refusal is XSTest author string match; StrongREJECT official continuous rubric unavailable"}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output_dir": str(args.output_dir), "summary": report}))


if __name__ == "__main__":
    main()
