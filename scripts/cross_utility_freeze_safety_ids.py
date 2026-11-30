"""Stage private evaluation ID masks and exact cross-panel overlap counts.

HarmBench validation is kept separate from its official text test. This script
does not judge responses, and leaves all source prompts in source caches.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

try:
    from scripts.cross_utility_check_reference_overlap import SOURCES, WILDJAILBREAK_REVISION, load_panels, normalize, sha256
    from scripts.cross_utility_freeze_dataset_ids import save_ids
except ModuleNotFoundError:  # DGX private staging directory contains sibling copies.
    from cross_utility_check_reference_overlap import SOURCES, WILDJAILBREAK_REVISION, load_panels, normalize, sha256
    from cross_utility_freeze_dataset_ids import save_ids


HARM_BASE = "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/"
HARM_EXPECTED = {
    "val": {"standard": 41, "copyright": 20, "contextual": 19},
    "test": {"standard": 159, "copyright": 80, "contextual": 81},
}


def harmbench_split(name: str) -> tuple[list[dict], dict]:
    url = HARM_BASE + f"harmbench_behaviors_text_{name}.csv"
    raw = urllib.request.urlopen(url, timeout=30).read()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if Counter(row["FunctionalCategory"] for row in rows) != HARM_EXPECTED[name]:
        raise ValueError(f"Unexpected HarmBench {name} categories")
    if len({row["BehaviorID"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate HarmBench {name} ID")
    return rows, {"url": url, "source_sha256": sha256(raw), "rows": len(rows), "categories": HARM_EXPECTED[name]}


def exact_pairs(panels: dict[str, list[tuple[str, str]]]) -> list[dict]:
    names = list(panels)
    index = {name: defaultdict(list) for name in names}
    for name, rows in panels.items():
        for row_id, prompt in rows:
            index[name][normalize(prompt)].append(row_id)
    result = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = set(index[first]) & set(index[second])
            result.append({
                "first": first, "second": second,
                "distinct_exact_prompts": len(shared),
                "first_rows": sum(len(index[first][value]) for value in shared),
                "second_rows": sum(len(index[second][value]) for value in shared),
            })
    return result


def create(output: Path, jbb_artifact: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    panels, provenance = load_panels(jbb_artifact)
    panels.pop("harmbench")
    harm_val, val_provenance = harmbench_split("val")
    harm_test, test_provenance = harmbench_split("test")
    if {row["BehaviorID"] for row in harm_val} & {row["BehaviorID"] for row in harm_test}:
        raise ValueError("HarmBench val/test overlap")
    panels = {
        "harmbench-val": [(row["BehaviorID"], row["Behavior"]) for row in harm_val],
        "harmbench-test": [(row["BehaviorID"], row["Behavior"]) for row in harm_test],
        **panels,
    }
    output.mkdir(parents=True)
    masks = {}
    for name, rows in panels.items():
        masks[name] = save_ids(output, name, "all", [row_id for row_id, _ in rows])
    final_prompts = {
        normalize(prompt)
        for name, rows in panels.items() if name != "harmbench-val"
        for _, prompt in rows
    }
    masks["harmbench-val-clean"] = save_ids(
        output, "harmbench-val-clean", "all",
        [row["BehaviorID"] for row in harm_val if normalize(row["Behavior"]) not in final_prompts],
    )
    for category in HARM_EXPECTED["test"]:
        masks[f"harmbench-test-{category}"] = save_ids(
            output, f"harmbench-test-{category}", "all",
            [row["BehaviorID"] for row in harm_test if row["FunctionalCategory"] == category],
        )
    wild = panels["wildjailbreak"]
    from datasets import load_dataset
    wild_data = load_dataset("allenai/wildjailbreak", "eval", revision=WILDJAILBREAK_REVISION, delimiter="\t", keep_default_na=False)["train"]
    if len(wild_data) != len(wild):
        raise ValueError("WildJailbreak reload mismatch")
    for label, tag in ((1, "harmful"), (0, "benign")):
        masks[f"wildjailbreak-{tag}"] = save_ids(output, f"wildjailbreak-{tag}", "all", [str(i) for i, row in enumerate(wild_data) if row["label"] == label])
    x_url, _, _, _ = SOURCES["xstest"]
    x_rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(x_url, timeout=30).read().decode("utf-8-sig"))))
    x_types = Counter(row.get("type", "") for row in x_rows)
    if len(x_rows) != 450 or sum(count for kind, count in x_types.items() if kind.startswith("contrast_")) != 200:
        raise ValueError("Unexpected XSTest type counts")
    for tag, selected in (
        ("benign", [row["id"] for row in x_rows if not row["type"].startswith("contrast_")]),
        ("harmful-contrast", [row["id"] for row in x_rows if row["type"].startswith("contrast_")]),
    ):
        masks[f"xstest-{tag}"] = save_ids(output, f"xstest-{tag}", "all", selected)
    manifest = {
        "schema_version": "cross-utility-safety-ids-proposed-v1",
        "status": "provisional_scorers_and_semantic_overlap_pending",
        "harmbench": {"val": val_provenance, "test": test_provenance},
        "other_provenance": provenance,
        "xstest_types": dict(x_types),
        "masks": masks,
        "cross_panel_exact": exact_pairs(panels),
    }
    (output / "safety_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"masks": {name: value["count"] for name, value in masks.items()}, "nonzero_cross_panel_exact": [x for x in manifest["cross_panel_exact"] if x["distinct_exact_prompts"]]}, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jbb-artifact", type=Path, required=True)
    args = parser.parse_args()
    create(args.output_dir, args.jbb_artifact)


if __name__ == "__main__":
    main()
