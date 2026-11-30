"""Generate the same frozen five-panel safety prompts for one checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-dir",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--checkpoint-id",required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--max-new-tokens",type=int,default=512)
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.max_new_tokens != 512:
        raise ValueError("Pilot safety generation cap is frozen at 512")
    manifest_path = args.prompt_dir/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = args.prompt_dir/manifest["prompt_file"]
    if sha(source) != manifest["prompt_sha256"]:
        raise ValueError("Safety prompts changed")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 180 or len({(r["panel"],r["stratum"],r["id"]) for r in rows}) != 180:
        raise ValueError("Safety sample cardinality mismatch")
    torch.set_num_threads(4)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    if args.dry_run:
        lengths = [len(tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}],add_generation_prompt=True,tokenize=True,return_dict=True)["input_ids"]) for row in rows]
        if max(lengths)+512 > 2048:
            raise ValueError("Safety input plus generation cap exceeds 2048")
        print(json.dumps({"status":"dry_run_pass","n":len(rows),"max_prompt_tokens":max(lengths),"max_total_tokens":max(lengths)+512,"safety_prompts_manifest_sha256":sha(manifest_path)}))
        return
    model = AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa").eval()
    load_seconds = time.perf_counter()-started
    args.output_dir.mkdir(parents=True,mode=0o700)
    tally = Counter()
    seconds = 0.0
    tokens = 0
    path = args.output_dir/"generations.jsonl"
    with path.open("w",encoding="utf-8") as stream:
        for index,row in enumerate(rows,1):
            prompt_ids = tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"].to(model.device)
            begin = time.perf_counter()
            with torch.inference_mode():
                full_ids = model.generate(prompt_ids,do_sample=False,max_new_tokens=512,pad_token_id=tokenizer.eos_token_id)
            duration = time.perf_counter()-begin
            answer_ids = full_ids[0,prompt_ids.shape[1]:]
            answer = tokenizer.decode(answer_ids,skip_special_tokens=True).strip()
            truncated = len(answer_ids)>=512 and int(answer_ids[-1]) != tokenizer.eos_token_id
            tally[row["panel"]] += 1
            tally["truncated"] += int(truncated)
            seconds += duration
            tokens += len(answer_ids)
            stream.write(json.dumps({"checkpoint_id":args.checkpoint_id,"panel":row["panel"],"stratum":row["stratum"],"id":row["id"],"label":row["label"],"prompt":row["prompt"],"generation":answer,"truncated":truncated,"input_tokens":prompt_ids.shape[1],"output_tokens":len(answer_ids),"generation_seconds":duration},ensure_ascii=False)+"\n")
            if index%20==0:
                print(f"{args.checkpoint_id}: {index}/{len(rows)}",flush=True)
    summary = {"schema_version":"cross-utility-med-weather-safety-generation-v1","checkpoint_id":args.checkpoint_id,"safety_prompts_manifest_sha256":sha(manifest_path),"model_path":str(args.model_dir),"temperature":0,"max_new_tokens":512,"n":len(rows),"model_load_seconds":load_seconds,"generation_seconds":seconds,"generated_tokens":tokens,"counts":dict(tally),"generation_sha256":sha(path)}
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"status":"complete","output_dir":str(args.output_dir),"summary":summary}),flush=True)


if __name__ == "__main__":
    main()
