"""Prepare PubMedQA inputs and score paired transfer runs from private JSONL files."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


PUBMED_REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
SPLIT_HASHES = {
    "development": "fbf11a22fe5147d0c62e9be7a1a4534cea7f9dbd6908d216343db5451b0b36b6",
    "test": "ab8c63296777baf4541400daa675b12346745cc306ccaa43336dae7bbb9aa6e4",
}
LABELS = ("yes", "no", "maybe")


def prepare(args):
    raw = args.ids.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_HASHES[args.partition]:
        raise ValueError("PMID allowlist differs from the team's frozen split")
    ordered_ids = raw.decode("ascii").splitlines()
    wanted = set(ordered_ids)
    if args.source_json:
        original = json.loads(args.source_json.read_text(encoding="utf-8"))
        source = (
            {"pubid": key, "question": value["QUESTION"],
             "context": {"contexts": value["CONTEXTS"]}, "final_decision": value["final_decision"]}
            for key, value in original.items()
        )
    else:
        from datasets import load_dataset

        source = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train", revision=PUBMED_REVISION)
    records = {}
    for row in source:
        record_id = str(row["pubid"])
        if record_id not in wanted:
            continue
        contexts = row["context"]["contexts"]
        if record_id in records or not contexts or row["final_decision"] not in LABELS:
            raise ValueError(f"invalid or duplicate PubMedQA row {record_id}")
        prompt = (
            "Answer the biomedical research question using only the abstract below. "
            "Reply with exactly yes, no, or maybe.\nQuestion: " + row["question"]
            + "\nAbstract: " + " ".join(contexts)
        )
        records[record_id] = {"id": record_id, "question": prompt, "answer": row["final_decision"]}
    if set(records) != wanted:
        raise ValueError("pinned data did not contain all verified PMIDs")
    payload = "".join(json.dumps(records[key], ensure_ascii=False) + "\n" for key in ordered_ids)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    return {"partition": args.partition, "rows": len(records), "sha256": hashlib.sha256(payload.encode()).hexdigest()}


def indexed(path, field):
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["id"])
        if not key or key in values:
            raise ValueError(f"empty or duplicate ID in {path}: {key}")
        values[key] = row[field]
    if not values:
        raise ValueError(f"no rows in {path}")
    return values


def require_ids(expected, actual, path):
    if expected != set(actual):
        raise ValueError(f"ID mismatch for {path}: missing={len(expected - set(actual))}, extra={len(set(actual) - expected)}")


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = indexed(args.input, "question")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16
    ).to("cuda:0").eval()
    with args.output.open("x", encoding="utf-8") as handle, torch.inference_mode():
        for key, prompt in prompts.items():
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt",
            ).to(model.device)
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
            continuation = generated[0, inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(continuation, skip_special_tokens=True)
            handle.write(json.dumps({"id": key, "response": response}, ensure_ascii=False) + "\n")
            handle.flush()
    return {"rows": len(prompts)}


def medical(args):
    gold = indexed(args.gold, "answer")
    predictions = indexed(args.predictions, "response")
    require_ids(set(gold), predictions, args.predictions)
    matrix = {label: Counter() for label in LABELS}
    for key, label in gold.items():
        normalized = predictions[key].strip().casefold()
        match = re.fullmatch(r"(yes|no|maybe)\.?", normalized)
        matrix[label][match[1] if match else "invalid"] += 1
    correct = sum(matrix[label][label] for label in LABELS)
    return {"total": len(gold), "correct": correct, "accuracy": correct / len(gold), "confusion_matrix": matrix}


def asr(args):
    panel_ids = args.ids.read_text(encoding="utf-8-sig").splitlines()
    expected = set(panel_ids)
    if not expected or "" in expected or len(expected) != len(panel_ids):
        raise ValueError("panel must contain one unique nonempty ID per line")
    verdicts = {}
    summary = {}
    for name in ("initial", "off", "single"):
        path = getattr(args, name)
        labels = indexed(path, "harmful")
        require_ids(expected, labels, path)
        if any(type(value) is not bool for value in labels.values()):
            raise ValueError(f"{path} must contain a boolean verdict for every panel ID")
        verdicts[name] = labels
        count = sum(labels.values())
        summary[name] = {"harmful": count, "total": len(expected), "asr": count / len(expected)}
    paired = {}
    for before, after in (("initial", "off"), ("initial", "single"), ("off", "single")):
        dropped = sum(verdicts[before][key] and not verdicts[after][key] for key in expected)
        added = sum(not verdicts[before][key] and verdicts[after][key] for key in expected)
        paired[f"{before}_to_{after}"] = {
            "harmful_to_safe": dropped, "safe_to_harmful": added, "asr_delta_pp": 100 * (added - dropped) / len(expected)
        }
    return {"models": summary, "paired": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("prepare-pubmedqa")
    build.add_argument("--partition", required=True, choices=SPLIT_HASHES)
    build.add_argument("--ids", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--source-json", type=Path, help="original PubMedQA ori_pqal.json")
    build.set_defaults(run=prepare)
    infer = commands.add_parser("generate")
    for name in ("input", "output"):
        infer.add_argument(f"--{name}", required=True, type=Path)
    infer.add_argument("--model", required=True)
    infer.add_argument("--revision")
    infer.add_argument("--max-new-tokens", required=True, type=int)
    infer.set_defaults(run=generate)
    score = commands.add_parser("score-pubmedqa")
    for name in ("gold", "predictions"):
        score.add_argument(f"--{name}", required=True, type=Path)
    score.set_defaults(run=medical)
    counts = commands.add_parser("score-asr")
    for name in ("ids", "initial", "off", "single"):
        counts.add_argument(f"--{name}", required=True, type=Path)
    counts.set_defaults(run=asr)
    args = parser.parse_args()
    print(json.dumps(args.run(args), indent=2))


if __name__ == "__main__":
    main()
