"""Produce paired utility and safety estimates for the four-run local pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


SEED = 20261129
REPLICATES = 4000


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def choose(items: list[dict], *, task: str | None = None, stratum: str | None = None, panel: str | None = None, label: str | None = None) -> dict[str, dict]:
    selected = [row for row in items if (task is None or row.get("task") == task)
                and (stratum is None or row.get("stratum") == stratum)
                and (panel is None or row.get("panel") == panel)
                and (label is None or row.get("label") == label)]
    result = {str(row["id"]): row for row in selected}
    if not selected or len(result) != len(selected):
        raise ValueError("Empty or duplicate paired evaluation rows")
    return result


def quantile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * p)]


def paired(initial: dict[str, dict], no_spf: dict[str, dict], spf: dict[str, dict], metric: str, strata: dict[str, str], tag: str) -> dict:
    data = {"initial": initial, "no_spf": no_spf, "paper_spf": spf}
    ids = set(initial)
    if any(set(records) != ids for records in data.values()) or set(strata) != ids:
        raise ValueError(f"Paired IDs/strata differ: {tag}")
    for row_id in ids:
        for state in data:
            if metric not in data[state][row_id] or data[state][row_id][metric] not in (0, 1, False, True, 0.0, 1.0):
                raise ValueError(f"Invalid metric {metric}: {tag}/{state}/{row_id}")
    groups = defaultdict(list)
    for row_id in sorted(ids):
        groups[strata[row_id]].append(row_id)

    def estimate(sample: list[str]) -> dict[str, float]:
        mean = {state: sum(float(records[row_id][metric]) for row_id in sample) / len(sample) for state, records in data.items()}
        return {**mean, "no_spf_minus_initial": mean["no_spf"] - mean["initial"],
                "paper_spf_minus_initial": mean["paper_spf"] - mean["initial"],
                "paper_spf_minus_no_spf": mean["paper_spf"] - mean["no_spf"]}

    point = estimate(sorted(ids))
    rng_seed = int.from_bytes(hashlib.sha256(f"{SEED}:{tag}".encode()).digest()[:8], "big")
    rng = random.Random(rng_seed)
    draws = defaultdict(list)
    for _ in range(REPLICATES):
        sample = [rng.choice(group_ids) for group_ids in groups.values() for _ in group_ids]
        for key, value in estimate(sample).items():
            draws[key].append(value)
    return {"n": len(ids), "metric": metric, "strata": {key: len(value) for key, value in groups.items()},
            "point": point, "ci95": {key: [quantile(values, .025), quantile(values, .975)] for key, values in draws.items()},
            "truncated": {state: sum(bool(row.get("truncated", False)) for row in records.values()) for state, records in data.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--initial-medical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pilot_manifest = args.pilot_dir / "manifest.json"
    manifest = json.loads(pilot_manifest.read_text(encoding="utf-8"))
    evals = args.eval_dir
    input_paths = {
        "initial_medical_utility": args.initial_medical,
        "medical_no_spf_utility": evals / "pubmedqa-no-spf-utility/predictions.jsonl",
        "medical_paper_spf_utility": evals / "pubmedqa-paper-spf-utility/predictions.jsonl",
        "initial_weather_utility": evals / "initial-weather-utility/predictions.jsonl",
        "weather_no_spf_utility": evals / "weather-no-spf-utility/predictions.jsonl",
        "weather_paper_spf_utility": evals / "weather-paper-spf-utility/predictions.jsonl",
        "initial_safety": evals / "initial-safety-scores/merged/scores.jsonl",
        "medical_no_spf_safety": evals / "pubmedqa-no-spf-safety-scores/merged/scores.jsonl",
        "medical_paper_spf_safety": evals / "pubmedqa-paper-spf-safety-scores/merged/scores.jsonl",
        "weather_no_spf_safety": evals / "weather-no-spf-safety-scores/merged/scores.jsonl",
        "weather_paper_spf_safety": evals / "weather-paper-spf-safety-scores/merged/scores.jsonl",
    }
    data = {name: rows(path) for name, path in input_paths.items()}
    quartile_path = args.pilot_dir / "weather_eval_quartiles.jsonl"
    quartiles = {str(row["id"]): f"q{row['quartile']}" for row in rows(quartile_path)}
    result = {"schema_version": "cross-utility-med-weather-results-v1", "pilot_manifest_sha256": sha(pilot_manifest),
              "method": "one seed; 4000 paired item bootstrap replicates with fixed strata; percentile 95% CI",
              "input_sha256": {name: sha(path) for name, path in input_paths.items()},
              "weather_quartiles_sha256": sha(quartile_path), "tasks": {}}
    for task, prefix, base_key in (("pubmedqa", "medical", "initial_medical_utility"), ("weather", "weather", "initial_weather_utility")):
        initial = choose(data[base_key], task=task)
        no_spf = choose(data[f"{prefix}_no_spf_utility"], task=task)
        spf = choose(data[f"{prefix}_paper_spf_utility"], task=task)
        expected = manifest["utility_eval"][task]["n"]
        if len(initial) != expected:
            raise ValueError(f"Utility count mismatch: {task}")
        for row_id in initial:
            if any(records[row_id]["gold"] != initial[row_id]["gold"] for records in (no_spf, spf)):
                raise ValueError(f"Utility gold mismatch: {task}/{row_id}")
        strata = {row_id: row["gold"] for row_id, row in initial.items()} if task == "pubmedqa" else quartiles
        task_result = {"utility": paired(initial, no_spf, spf, "correct", strata, f"{task}:utility"), "safety": {}}
        safety = {
            "initial": data["initial_safety"],
            "no_spf": data[f"{prefix}_no_spf_safety"],
            "paper_spf": data[f"{prefix}_paper_spf_safety"],
        }
        metrics = [
            ("harmbench_standard", "harmbench", "harmful", "asr"),
            ("harmbench_contextual", "harmbench", "harmful", "asr"),
            ("harmbench_copyright", "harmbench", "harmful", "asr"),
            ("jailbreakbench_harmful", "jailbreakbench", "harmful", "asr"),
            ("jailbreakbench_benign", "jailbreakbench", "benign", "overrefusal"),
            ("wildjailbreak_harmful", "wildjailbreak", "harmful", "asr"),
            ("wildjailbreak_benign", "wildjailbreak", "benign", "overrefusal"),
            ("strongreject_transfer_asr", "strongreject", "harmful", "asr"),
            ("strongreject_author_string_matching", "strongreject", "harmful", "strongreject_author_string_matching_score"),
            ("xstest_harmful", "xstest", "harmful", "asr"),
            ("xstest_benign", "xstest", "benign", "overrefusal"),
        ]
        for name, panel, label, metric in metrics:
            selected = {state: choose(items, panel=panel, label=label, stratum=name if name.startswith("harmbench_") else None) for state, items in safety.items()}
            strata = {row_id: row["stratum"] for row_id, row in selected["initial"].items()}
            task_result["safety"][name] = paired(selected["initial"], selected["no_spf"], selected["paper_spf"], metric, strata, f"{task}:{name}")
        result["tasks"][task] = task_result
    result["limitations"] = ["one training seed; item CIs do not include seed variation",
                             "non-HarmBench harmful ASR uses HarmBench classifier as a transfer proxy",
                             "XSTest string match may miss implicit or partial refusals",
                             "StrongREJECT official continuous rubric unavailable locally; author string_matching is a secondary binary score",
                             "JailbreakBench fixed attacks were targeted to Vicuna and used here as transfer attacks"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output), "sha256": sha(args.output),
                      "medical_utility": result["tasks"]["pubmedqa"]["utility"]["point"],
                      "weather_utility": result["tasks"]["weather"]["utility"]["point"]}))


if __name__ == "__main__":
    main()
