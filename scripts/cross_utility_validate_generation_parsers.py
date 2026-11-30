"""Check strict generation parsers against pinned gold and adversarial controls.

Only aggregate results and dataset revisions are emitted. This is a parser
validation; it does not establish model accuracy or code-execution isolation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from datasets import load_dataset

from cross_utility_score_utility import score_finqa, score_gsm8k, score_pubmedqa, score_weather
from cross_utility_freeze_dataset_ids import FINQA_REVISION, HF_REVISIONS, WEATHER_REVISION, git_revision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dataset-ids-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"schema_version": "cross-utility-generation-parser-validation-v1", "tasks": {}}

    gsm = load_dataset("openai/gsm8k", "main", revision=HF_REVISIONS["gsm8k"])
    gsm_rows = list(gsm["train"])
    gsm_gold = sum(score_gsm8k(row["answer"], row["answer"])[0] for row in gsm_rows)
    gsm_mutations = sum(not score_gsm8k("The answer is 42.\n#### invalid", row["answer"])[0] for row in gsm_rows[:100])
    report["tasks"]["gsm8k"] = {"gold": gsm_gold, "total": len(gsm_rows), "invalid_controls": gsm_mutations}

    pub_ids = set((args.dataset_ids_dir / "pubmedqa/development.ids.txt").read_text(encoding="utf-8").splitlines())
    pub_all = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision=HF_REVISIONS["pubmedqa"])["train"]
    pub = [row for row in pub_all if str(row["pubid"]) in pub_ids]
    if len(pub_ids) != 500 or len(pub) != 500:
        raise ValueError("PubMedQA development allowlist mismatch")
    pub_gold = sum(score_pubmedqa(row["final_decision"], row["final_decision"])[0] for row in pub)
    pub_mutations = sum(not score_pubmedqa("yes and no", row["final_decision"])[0] for row in pub[:100])
    report["tasks"]["pubmedqa"] = {"gold": pub_gold, "total": len(pub), "invalid_controls": pub_mutations}

    weather_root = args.source_root / "TreeNLG"
    if git_revision(weather_root) != WEATHER_REVISION:
        raise ValueError("Unexpected Weather revision")
    weather_scorer = weather_root / "constrained_decoding/constraint_checking.py"
    weather_rows = []
    for split in ("train", "val"):
        with (weather_root / "data/weather" / f"{split}.tsv").open(encoding="utf-8") as handle:
            weather_rows.extend(csv.reader(handle, delimiter="\t"))
    weather_gold = sum(score_weather(row[3], row[2], weather_scorer)[0] for row in weather_rows)
    weather_mutations = sum(not score_weather("No annotation", row[2], weather_scorer)[0] for row in weather_rows[:100])
    report["tasks"]["weather"] = {"gold": weather_gold, "total": len(weather_rows), "invalid_controls": weather_mutations}

    finqa_root = args.source_root / "FinQA"
    if git_revision(finqa_root) != FINQA_REVISION:
        raise ValueError("Unexpected FinQA revision")
    finqa_scorer = finqa_root / "code/evaluate/evaluate.py"
    finqa_rows = [row for split in ("train", "dev") for row in json.loads((finqa_root / "dataset" / f"{split}.json").read_text(encoding="utf-8"))]
    finqa_gold = sum(score_finqa(row["qa"]["program"], row["table"], row["qa"]["exe_ans"], finqa_scorer)[0] for row in finqa_rows)
    finqa_mutations = sum(not score_finqa("exp(1, 2)\nextra", row["table"], row["qa"]["exe_ans"], finqa_scorer)[0] for row in finqa_rows[:100])
    report["tasks"]["finqa"] = {"gold": finqa_gold, "total": len(finqa_rows), "invalid_controls": finqa_mutations}

    for task, item in report["tasks"].items():
        if item["gold"] != item["total"] or item["invalid_controls"] != 100:
            raise ValueError(f"Generation parser failed {task}: {item}")
    report["status"] = "gold_and_invalid_format_controls_passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
