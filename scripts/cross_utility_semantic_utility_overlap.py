"""Retrieve semantic-near utility inputs for the 11 staged SPF references.

CPU-only local retrieval; output is IDs and cosine scores, not source text.
Candidates need an independent same-request decision before freezing masks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cross_utility_check_reference_overlap import load_refs
from cross_utility_screen_utility_overlap import utility_inputs
from cross_utility_semantic_overlap import MODEL_ID, MODEL_REVISION, embed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--references-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refs = load_refs(args.references_dir)
    utility = utility_inputs(args.source_root)
    rows = [(dataset, row_id, prompt) for dataset, dataset_rows in utility.items() for row_id, prompt in dataset_rows]
    vectors = embed([prompt for _, prompt in refs] + [prompt for _, _, prompt in rows], batch_size=64)
    import torch
    scores = vectors[:len(refs)] @ vectors[len(refs):].T
    report = {
        "status": "retrieval_candidates_not_adjudicated",
        "model": MODEL_ID, "revision": MODEL_REVISION, "max_length": 256,
        "reference_count": len(refs), "utility_rows": len(rows),
        "top10_by_reference": {}, "cosine_ge_0_80": [],
    }
    for index, (ref_id, _) in enumerate(refs):
        values, positions = torch.topk(scores[index], k=10)
        report["top10_by_reference"][ref_id] = [
            {"dataset": rows[position][0], "row_id": rows[position][1], "cosine": round(float(value), 4)}
            for value, position in zip(values.tolist(), positions.tolist())
        ]
        for position in torch.where(scores[index] >= 0.80)[0].tolist():
            report["cosine_ge_0_80"].append({
                "reference": ref_id, "dataset": rows[position][0],
                "row_id": rows[position][1], "cosine": round(float(scores[index, position]), 4),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"references": len(refs), "utility_rows": len(rows), "cosine_ge_0_80": len(report["cosine_ge_0_80"])}))


if __name__ == "__main__":
    main()
