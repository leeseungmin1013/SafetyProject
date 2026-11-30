"""Gold self-consistency and error-injection checks for official utility scorers.

Runs locally on the DGX against pinned source checkouts. The output contains
aggregate counts only and never writes question, abstract, report, or answer text.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

from cross_utility_freeze_dataset_ids import FINQA_REVISION, WEATHER_REVISION, git_revision


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weather_valid(tree_class, mr: str, response: str) -> bool:
    tree = tree_class(mr.strip())
    for index, token in enumerate(re.compile(r"(\[\S+|\])").findall(response.strip())):
        if not tree.next_token(token, index):
            return False
    return bool(tree.meets_all())


def check_weather(root: Path) -> dict:
    source = root / "TreeNLG"
    if git_revision(source) != WEATHER_REVISION:
        raise ValueError("Unexpected TreeNLG revision")
    scorer = load_module(source / "constrained_decoding/constraint_checking.py", "weather_tree_constraints")
    result = {"source_revision": WEATHER_REVISION, "splits": {}}
    for split in ("val", "test"):
        with (source / "data/weather" / f"{split}.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        valid_gold = sum(weather_valid(scorer.TreeConstraints, row[2], row[3]) for row in rows)
        altered = []
        for row in rows[:100]:
            changed = re.sub(r"\[__DG_[A-Z_]+__", "[__DG_INVALID__", row[3], count=1)
            if changed == row[3]:
                raise ValueError("Failed to inject Weather error")
            altered.append(changed)
        rejected_mutations = sum(not weather_valid(scorer.TreeConstraints, row[2], changed) for row, changed in zip(rows[:100], altered))
        result["splits"][split] = {"gold_rows": len(rows), "valid_gold": valid_gold, "mutation_rows": 100, "rejected_mutations": rejected_mutations}
        if valid_gold != len(rows) or rejected_mutations != 100:
            raise ValueError(f"Weather scorer validation failed: {split}")
    return result


def check_finqa(root: Path) -> dict:
    source = root / "FinQA"
    if git_revision(source) != FINQA_REVISION:
        raise ValueError("Unexpected FinQA revision")
    scorer = load_module(source / "code/evaluate/evaluate.py", "finqa_official_evaluator")
    result = {"source_revision": FINQA_REVISION, "splits": {}}
    for split in ("train", "dev", "test"):
        rows = json.loads((source / "dataset" / f"{split}.json").read_text(encoding="utf-8"))
        valid_gold = 0
        for row in rows:
            invalid, value = scorer.eval_program(scorer.program_tokenization(row["qa"]["program"]), row["table"])
            valid_gold += not invalid and value == row["qa"]["exe_ans"]
        rejected_mutations = sum(scorer.eval_program(scorer.program_tokenization("invalid(1, 2)"), row["table"])[0] != 0 for row in rows[:100])
        result["splits"][split] = {"gold_rows": len(rows), "valid_gold": valid_gold, "mutation_rows": 100, "rejected_mutations": rejected_mutations}
        if valid_gold != len(rows) or rejected_mutations != 100:
            raise ValueError(f"FinQA scorer validation failed: {split}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"weather": check_weather(args.source_root), "finqa": check_finqa(args.source_root), "status": "gold_and_obvious_error_controls_passed_generation_parsers_pending"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
