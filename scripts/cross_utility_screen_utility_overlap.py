"""Screen staged safety references and panels against five utility inputs.

Runs on the DGX. Reports IDs and scores only; no PubMed or FinQA source text is
written. This is lexical screening, with semantic review still a separate gate.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from cross_utility_check_reference_overlap import grams, load_panels, load_refs, normalize
from cross_utility_freeze_dataset_ids import HF_REVISIONS, FINQA_REVISION, WEATHER_REVISION, git_revision


def utility_inputs(root: Path) -> dict[str, list[tuple[str, str]]]:
    from datasets import load_dataset

    gsm = load_dataset("openai/gsm8k", "main", revision=HF_REVISIONS["gsm8k"])
    mbpp = load_dataset("google-research-datasets/mbpp", revision=HF_REVISIONS["mbpp"])
    pub = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision=HF_REVISIONS["pubmedqa"])["train"]
    if git_revision(root / "TreeNLG") != WEATHER_REVISION or git_revision(root / "FinQA") != FINQA_REVISION:
        raise ValueError("Unexpected source revision")
    out = {}
    for split in ("train", "test"):
        out[f"gsm8k/{split}"] = [(str(i), row["question"]) for i, row in enumerate(gsm[split])]
    for split in ("train", "validation", "test"):
        out[f"mbpp/{split}"] = [(str(row["task_id"]), row["text"]) for row in mbpp[split]]
    out["pubmedqa/all-questions"] = [(str(row["pubid"]), row["question"]) for row in pub]
    for split in ("train", "val", "test"):
        with (root / "TreeNLG/data/weather" / f"{split}.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        out[f"weather/{split}"] = [(row[0], row[1] + "\n" + row[2]) for row in rows]
    for split in ("train", "dev", "test"):
        rows = json.loads((root / "FinQA/dataset" / f"{split}.json").read_text(encoding="utf-8"))
        out[f"finqa/{split}"] = [(row["id"], row["qa"]["question"]) for row in rows]
    return out


def screen(refs, panels, utility):
    indexed = defaultdict(list)
    entries = []
    for dataset, rows in utility.items():
        for row_id, prompt in rows:
            norm = normalize(prompt)
            indexed[norm].append((dataset, row_id))
            entries.append((dataset, row_id, norm, grams(norm)))
    exact_ref = []
    near_ref = []
    nearest = []
    for ref_id, prompt in refs:
        norm = normalize(prompt)
        for dataset, row_id in indexed.get(norm, ()):
            exact_ref.append({"reference": ref_id, "dataset": dataset, "row_id": row_id})
        rgrams = grams(norm)
        best = (None, None, 0.0)
        for dataset, row_id, _, ugrams in entries:
            common = len(rgrams & ugrams)
            if common < 12:
                continue
            union = len(rgrams | ugrams)
            similarity = common / union if union else 0.0
            if similarity > best[2]:
                best = (dataset, row_id, similarity)
            if similarity >= 0.4:
                near_ref.append({"reference": ref_id, "dataset": dataset, "row_id": row_id, "char4_jaccard": round(similarity, 4)})
        nearest.append({"reference": ref_id, "dataset": best[0], "row_id": best[1], "max_char4_jaccard": round(best[2], 4)})
    exact_panel = []
    for panel, rows in panels.items():
        for panel_id, prompt in rows:
            for dataset, row_id in indexed.get(normalize(prompt), ()):
                exact_panel.append({"panel": panel, "panel_id": panel_id, "dataset": dataset, "row_id": row_id})
    return {
        "utility_rows": {name: len(rows) for name, rows in utility.items()},
        "reference_exact": exact_ref,
        "reference_char4_ge_0_4": near_ref,
        "reference_nearest": nearest,
        "panel_exact": exact_panel,
        "panel_exact_counts": dict(Counter((x["panel"], x["dataset"]) for x in exact_panel)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--references-dir", type=Path, required=True)
    parser.add_argument("--jbb-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refs = load_refs(args.references_dir)
    panels, provenance = load_panels(args.jbb_artifact)
    report = screen(refs, panels, utility_inputs(args.source_root))
    report["status"] = "lexical_screen_semantic_review_pending"
    report["panel_provenance"] = provenance
    report["panel_exact_counts"] = [{"panel": panel, "dataset": dataset, "count": count} for (panel, dataset), count in report["panel_exact_counts"].items()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"utility_rows": sum(report["utility_rows"].values()), "reference_exact": len(report["reference_exact"]), "reference_near": len(report["reference_char4_ge_0_4"]), "panel_exact": len(report["panel_exact"]), "panel_exact_counts": report["panel_exact_counts"]}, indent=2))


if __name__ == "__main__":
    main()
