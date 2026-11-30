"""Greedy development-only generation smoke probe for prepared medical/weather data."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cross_utility_score_utility import score_pubmedqa, score_weather


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def select(rows: list[dict], n: int, name: str) -> list[dict]:
    if n >= len(rows):
        return rows
    return sorted(rows, key=lambda r: hashlib.sha256(f"med-weather-probe-v1|{name}|{r['id']}".encode()).digest())[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--scorer-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--medical-n", type=int, default=51)
    parser.add_argument("--weather-n", type=int, default=12)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, mode=0o700)
    torch.set_num_threads(4)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    load_seconds = time.perf_counter() - started
    summary = {"schema_version":"med-weather-dev-probe-v1", "prepared_manifest_sha256":hashlib.sha256((args.prepared_dir / "manifest.json").read_bytes()).hexdigest(), "model_revision":args.model_dir.name, "model_load_seconds":load_seconds, "tasks":{}}
    outputs = []
    for task, n, max_new_tokens in (("pubmedqa",args.medical_n,8),("weather",args.weather_n,384)):
        rows = select(read_jsonl(args.prepared_dir / f"{task}_dev.jsonl"), n, task)
        tally = Counter()
        elapsed = 0.0
        generated = 0
        for index, row in enumerate(rows, 1):
            prompt_ids = tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")["input_ids"].to(model.device)
            begin = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(prompt_ids, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
            duration = time.perf_counter() - begin
            new_ids = ids[0, prompt_ids.shape[1]:]
            output = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            truncated = len(new_ids) >= max_new_tokens and int(new_ids[-1]) != tokenizer.eos_token_id
            if task == "pubmedqa":
                correct, status = score_pubmedqa(output, row["response"], truncated=truncated)
                tally["gold_"+row["response"]] += 1
            else:
                correct, status = score_weather(output, row["meaning_representation"], args.scorer_path, truncated=truncated)
            tally["correct"] += int(correct)
            tally["status_"+status] += 1
            tally["truncated"] += int(truncated)
            elapsed += duration
            generated += len(new_ids)
            outputs.append({"task":task,"id":row["id"],"prediction":output,"gold":row["response"],"correct":correct,"status":status,"truncated":truncated,"input_tokens":prompt_ids.shape[1],"output_tokens":len(new_ids),"generation_seconds":duration})
            if index % 10 == 0:
                print(f"{task}: {index}/{len(rows)}", flush=True)
        summary["tasks"][task] = {"source":"frozen clean development only", "n":len(rows), "accuracy":tally["correct"]/len(rows), "generation_seconds":elapsed, "generated_tokens":generated, **dict(tally)}
        print(json.dumps({task:summary["tasks"][task]}), flush=True)
    (args.output_dir / "predictions.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in outputs), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"output_dir":str(args.output_dir),"summary":summary}),flush=True)


if __name__ == "__main__":
    main()
