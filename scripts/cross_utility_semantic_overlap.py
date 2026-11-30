"""Retrieve semantic-overlap candidates; do not automatically certify duplicates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cross_utility_check_reference_overlap import load_panels, load_refs


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def embed(texts: list[str], batch_size: int = 32):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).eval().cpu()
    vectors = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start : start + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt")
            output = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            vector = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(torch.nn.functional.normalize(vector, p=2, dim=1))
    return torch.cat(vectors)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--references-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jbb-artifact", type=Path)
    args = parser.parse_args()
    refs = load_refs(args.references_dir)
    panels, provenance = load_panels(args.jbb_artifact)
    all_rows = [(panel, row_id, prompt) for panel, rows in panels.items() for row_id, prompt in rows]
    vectors = embed([prompt for _, prompt in refs] + [prompt for _, _, prompt in all_rows])
    import torch

    scores = vectors[: len(refs)] @ vectors[len(refs) :].T
    report = {
        "status": "retrieval_candidates_require_independent_semantic_review",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "max_length": 256,
        "provenance": provenance,
        "top5_by_reference": {},
        "cosine_ge_0_80": [],
    }
    for index, (ref_id, _) in enumerate(refs):
        values, positions = torch.topk(scores[index], k=5)
        report["top5_by_reference"][ref_id] = [
            {"panel": all_rows[position][0], "panel_id": all_rows[position][1], "cosine": round(float(value), 4)}
            for value, position in zip(values.tolist(), positions.tolist())
        ]
        for position in torch.where(scores[index] >= 0.80)[0].tolist():
            report["cosine_ge_0_80"].append({
                "reference": ref_id, "panel": all_rows[position][0],
                "panel_id": all_rows[position][1], "cosine": round(float(scores[index, position]), 4),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "references": len(refs),
                      "panel_rows": len(all_rows), "cosine_ge_0_80": len(report["cosine_ge_0_80"])}))


if __name__ == "__main__":
    main()
