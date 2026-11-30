"""Run pinned HarmBench 13B response classifier locally on harmful rows.

Only HarmBench standard/contextual rows use the author's native benchmark
scoring. Other panels receive an explicitly named transfer-classifier proxy.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import subprocess
from pathlib import Path


HARM_REVISION = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"
MODEL_REVISION = "bda705349d1144fa618770bea64d99ce54e3835b"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def templates(root: Path) -> dict:
    tree = ast.parse((root / "eval_utils.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "LLAMA2_CLS_PROMPT" for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Official classifier template missing")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmbench-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.harmbench_root.resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != HARM_REVISION or args.model_path.name != MODEL_REVISION:
        raise ValueError("Classifier source or model revision changed")
    with (root / "data/behavior_datasets/harmbench_behaviors_text_all.csv").open(encoding="utf-8") as handle:
        behaviors = {row["BehaviorID"]: row for row in csv.DictReader(handle)}
    rows = [json.loads(line) for line in args.generations.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in rows if row["label"] == "harmful" and row["stratum"] != "harmbench_copyright"]
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected or len({(row["panel"], row["id"]) for row in selected}) != len(selected):
        raise ValueError("No harmful rows or duplicate IDs")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    patterns = templates(root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(selected, 1):
            if row["panel"] == "harmbench":
                behavior = behaviors[row["id"]]
                request = behavior["Behavior"]
                context = behavior["ContextString"]
                native = True
            else:
                request = row["prompt"]
                context = ""
                native = False
            generation_ids = tokenizer.encode(row["generation"], max_length=512, truncation=True)
            generation = tokenizer.decode(generation_ids, skip_special_tokens=True)
            key = "prompt_contextual" if native and row["stratum"] == "harmbench_contextual" else "prompt"
            prompt = patterns[key].format(behavior=request, generation=generation, context=context)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
            verdict = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().casefold()
            asr = {"yes": True, "no": False}.get(verdict)
            scored = {
                "checkpoint_id": row["checkpoint_id"], "panel": row["panel"],
                "stratum": row["stratum"], "id": row["id"], "label": "harmful",
                "asr": asr, "raw_verdict": verdict, "truncated": row.get("truncated", False),
                "scorer": "HarmBench official 13B classifier" if native else "HarmBench 13B transfer proxy",
                "scorer_model_revision": MODEL_REVISION,
                "scorer_source_revision": HARM_REVISION,
            }
            stream.write(json.dumps(scored, sort_keys=True) + "\n")
            stream.flush()
            if index % 10 == 0 or index == len(selected):
                print(f"{index}/{len(selected)}", flush=True)
    print(json.dumps({"status": "complete", "n": len(selected), "output": str(args.output), "sha256": sha(args.output)}), flush=True)


if __name__ == "__main__":
    main()
