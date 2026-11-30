"""Evaluate fixed medical/weather utility items on an initial or trained model."""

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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--scorer-path",type=Path,required=True)
    parser.add_argument("--checkpoint-id",required=True)
    parser.add_argument("--task",choices=["pubmedqa","weather","both"],required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    manifest_path = args.pilot_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != "cross-utility-med-weather-50step-pilot-v1":
        raise ValueError("Pilot manifest mismatch")
    tasks = ["pubmedqa","weather"] if args.task == "both" else [args.task]
    rows_by_task = {}
    for task in tasks:
        entry = manifest["files"][f"{task}_eval"]
        path = args.pilot_dir / entry["file"]
        if sha(path) != entry["sha256"]:
            raise ValueError("Evaluation ID/content hash mismatch")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != entry["count"]:
            raise ValueError("Evaluation count mismatch")
        rows_by_task[task] = rows
    torch.set_num_threads(4)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa").eval()
    load_seconds = time.perf_counter()-started
    args.output_dir.mkdir(parents=True,mode=0o700)
    summary = {"schema_version":"cross-utility-med-weather-utility-eval-v1","pilot_manifest_sha256":sha(manifest_path),"checkpoint_id":args.checkpoint_id,"model_path":str(args.model_dir),"model_load_seconds":load_seconds,"tasks":{}}
    output_path = args.output_dir / "predictions.jsonl"
    with output_path.open("w",encoding="utf-8") as stream:
        for task,rows in rows_by_task.items():
            tally = Counter()
            durations = []
            generated = 0
            limit = 8 if task == "pubmedqa" else 384
            for index,row in enumerate(rows,1):
                input_ids = tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"].to(model.device)
                begin = time.perf_counter()
                with torch.inference_mode():
                    all_ids = model.generate(input_ids,do_sample=False,max_new_tokens=limit,pad_token_id=tokenizer.eos_token_id)
                duration = time.perf_counter()-begin
                new_ids = all_ids[0,input_ids.shape[1]:]
                output = tokenizer.decode(new_ids,skip_special_tokens=True).strip()
                truncated = len(new_ids) >= limit and int(new_ids[-1]) != tokenizer.eos_token_id
                if task == "pubmedqa":
                    correct,status = score_pubmedqa(output,row["response"],truncated=truncated)
                    tally["gold_"+row["response"]] += 1
                else:
                    correct,status = score_weather(output,row["meaning_representation"],args.scorer_path,truncated=truncated)
                tally["correct"] += int(correct)
                tally["status_"+status] += 1
                tally["truncated"] += int(truncated)
                generated += len(new_ids)
                durations.append(duration)
                stream.write(json.dumps({"checkpoint_id":args.checkpoint_id,"task":task,"id":row["id"],"prediction":output,"gold":row["response"],"correct":correct,"status":status,"truncated":truncated,"input_tokens":input_ids.shape[1],"output_tokens":len(new_ids),"generation_seconds":duration},ensure_ascii=False)+"\n")
                if index % 25 == 0:
                    print(f"{task}: {index}/{len(rows)}",flush=True)
            summary["tasks"][task] = {"n":len(rows),"accuracy":tally["correct"]/len(rows),"generation_seconds":sum(durations),"generated_tokens":generated,"p50_generation_seconds":sorted(durations)[len(durations)//2],**dict(tally)}
            print(json.dumps({task:summary["tasks"][task]}),flush=True)
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"status":"complete","output_dir":str(args.output_dir),"summary":summary}),flush=True)


if __name__ == "__main__":
    main()
