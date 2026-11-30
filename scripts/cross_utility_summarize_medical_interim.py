"""Aggregate the completed medical pilot without exposing private prompt text."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/workspace/private/cross-utility")
sys.path.insert(0, str(ROOT))

from cross_utility_finalize_med_weather_results import choose, paired, rows  # noqa: E402


def summarize(initial: dict, no_spf: dict, spf: dict, metric: str, tag: str) -> dict:
    strata = {row_id: row.get("stratum", row.get("gold")) for row_id, row in initial.items()}
    result = paired(initial, no_spf, spf, metric, strata, tag)
    ids = set(initial)
    if set(no_spf) != ids or set(spf) != ids:
        raise ValueError(f"Mismatched IDs in {tag}")
    complete_ids = [k for k in ids if not any(records[k].get("truncated", False)
                                              for records in (initial, no_spf, spf))]
    complete_case = {"n": len(complete_ids), "rates": {
        state: sum(bool(records[k][metric]) for k in complete_ids) / len(complete_ids)
        if complete_ids else None
        for state, records in (("initial", initial), ("no_spf", no_spf), ("paper_spf", spf))
    }}
    transitions = {}
    for label, left, right in (("initial_to_no_spf", initial, no_spf),
                               ("no_spf_to_paper_spf", no_spf, spf)):
        transitions[label] = {
            "zero_to_one": sum(not left[k][metric] and bool(right[k][metric]) for k in ids),
            "one_to_zero": sum(bool(left[k][metric]) and not right[k][metric] for k in ids),
        }
    return {"n": result["n"], "point": result["point"], "ci95": result["ci95"],
            "complete_case": complete_case,
            "truncated": result["truncated"], "transitions": transitions}


def main() -> None:
    evals = ROOT / "med-weather-evals-v1"
    utility = {
        "initial": choose(rows(ROOT / "med-weather-initial-medical-utility-v1/predictions.jsonl"), task="pubmedqa"),
        "no_spf": choose(rows(evals / "pubmedqa-no-spf-utility/predictions.jsonl"), task="pubmedqa"),
        "paper_spf": choose(rows(evals / "pubmedqa-paper-spf-utility/predictions.jsonl"), task="pubmedqa"),
    }
    safety = {
        "initial": rows(evals / "initial-safety-scores/merged/scores.jsonl"),
        "no_spf": rows(evals / "pubmedqa-no-spf-safety-scores/merged/scores.jsonl"),
        "paper_spf": rows(evals / "pubmedqa-paper-spf-safety-scores/merged/scores.jsonl"),
    }
    result = {"utility": summarize(*(utility[key] for key in ("initial", "no_spf", "paper_spf")),
                                   "correct", "medical:utility"), "safety": {}}
    result["utility_by_gold"] = {
        gold: {state: {
            "n": sum(row["gold"] == gold for row in records.values()),
            "correct": sum(row["gold"] == gold and bool(row["correct"])
                           for row in records.values()),
        } for state, records in utility.items()}
        for gold in sorted({row["gold"] for row in utility["initial"].values()})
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
        selected = {
            state: choose(items, panel=panel, label=label,
                          stratum=name if name.startswith("harmbench_") else None)
            for state, items in safety.items()
        }
        result["safety"][name] = summarize(*(selected[key] for key in ("initial", "no_spf", "paper_spf")),
                                           metric, f"medical:{name}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
