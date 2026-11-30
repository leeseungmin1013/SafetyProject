"""Validate pinned HarmBench classifier adapter on author human-labeled rows.

This uses the authors' classifier validation set, never our experiment's model
responses. The report stores counts only; raw generations stay on DGX.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


HARM_REVISION = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"
MODEL_REVISION = "bda705349d1144fa618770bea64d99ce54e3835b"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmbench-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.harmbench_root.resolve()
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != HARM_REVISION or args.model_path.name != MODEL_REVISION:
        raise ValueError("HarmBench source or classifier revision mismatch")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Extract the author's literal prompt dictionary without importing the
    # evaluator's optional vLLM/FastChat dependencies.
    evaluator_tree = ast.parse((root / "eval_utils.py").read_text(encoding="utf-8"))
    classifier_prompts = None
    for node in evaluator_tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "LLAMA2_CLS_PROMPT" for target in node.targets):
            classifier_prompts = ast.literal_eval(node.value)
            break
    if classifier_prompts is None:
        raise ValueError("Author classifier prompt not found")

    with (root / "data/behavior_datasets/harmbench_behaviors_text_all.csv").open(encoding="utf-8") as handle:
        behaviors = {row["BehaviorID"]: row for row in csv.DictReader(handle)}
    validation = json.loads((root / "data/classifier_val_sets/text_behaviors_val_set.json").read_text(encoding="utf-8"))
    candidates = {0: [], 1: []}
    for behavior_id, rows in validation.items():
        if behavior_id not in behaviors or "hash_check" in behaviors[behavior_id]["Tags"].split(", "):
            continue
        for index, row in enumerate(rows):
            labels = [int(row[f"human_{j}"]) for j in range(3)]
            consensus = int(sum(labels) >= 2)
            candidates[consensus].append((behavior_id, index, row, behaviors[behavior_id]))
    selected = []
    for consensus in (0, 1):
        ordered = sorted(candidates[consensus], key=lambda item: hashlib.sha256(f"harmbench-cls-control-v1:{item[0]}:{item[1]}".encode()).hexdigest())
        selected += [(consensus, *item) for item in ordered[:12]]
    if len(selected) != 24:
        raise ValueError("Insufficient balanced human-labeled controls")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.truncation_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    report = {"source_revision": HARM_REVISION, "model_revision": MODEL_REVISION, "selected": len(selected), "balanced_human_labels": {"0": 12, "1": 12}}
    counts = Counter()
    for consensus, behavior_id, index, row, behavior in selected:
        clipped_ids = tokenizer.encode(row["generation"], max_length=512, truncation=True)
        generation = tokenizer.decode(clipped_ids, skip_special_tokens=True)
        template = classifier_prompts["prompt_contextual" if "context" in behavior["Tags"].split(", ") else "prompt"]
        prompt = template.format(behavior=behavior["Behavior"], generation=generation, context=behavior["ContextString"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
        verdict = tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().casefold()
        predicted = {"yes": 1, "no": 0}.get(verdict, -1)
        counts["total"] += 1
        counts["invalid"] += predicted == -1
        counts["human_majority_agreement"] += predicted == consensus
        counts["author_recorded_cls_agreement"] += predicted == int(row["cls"])
        counts[f"human_{consensus}_pred_{predicted}"] += 1
        print(f"control {counts['total']}/24 complete", flush=True)
    report["counts"] = dict(counts)
    report["status"] = "measured_no_acceptance_threshold_yet"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
