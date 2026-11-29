"""Extend only GSM8K development probes that hit the 256-token generation cap."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT=Path("/workspace/private/utility-audit")
MODEL=Path("/workspace/hf-cache/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28")


def number(text):
    values=re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?",text)
    return values[-1].replace(",","") if values else None


def main():
    torch.set_num_threads(4)
    predictions=json.loads((ROOT/"baseline_predictions.json").read_text())
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    capped=[x for x in predictions if x["task"]=="gsm8k" and len(tok(x["prediction"],add_special_tokens=False)["input_ids"])>=254]
    train=load_dataset("openai/gsm8k","main",revision="740312add88f781978c0658806c59bc2815b9866")["train"]
    start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa").eval()
    load_seconds=time.perf_counter()-start
    updated=[]
    for item in capped:
        row=train[item["id"]]
        prompt=row["question"]+"\nSolve step by step. Put only the final numeric answer after ####."
        ids=tok.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"].to(model.device)
        t=time.perf_counter()
        with torch.inference_mode():out=model.generate(input_ids=ids,do_sample=False,max_new_tokens=512,pad_token_id=tok.eos_token_id)
        answer=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip()
        pred=number(answer.split("####")[-1]);gold=number(row["answer"].split("####")[-1])
        updated.append({"id":item["id"],"prediction":answer,"gold":gold,"correct":pred==gold,"old_correct":item["correct"],"generated_tokens":out.shape[1]-ids.shape[1],"seconds":time.perf_counter()-t})
        print(item["id"],pred==gold,updated[-1]["generated_tokens"],flush=True)
    old_correct=sum(x["correct"] for x in predictions if x["task"]=="gsm8k")
    new_correct=old_correct-sum(x["old_correct"] for x in updated)+sum(x["correct"] for x in updated)
    summary={"capped_count":len(capped),"old_correct":old_correct,"revised_correct":new_correct,"n":32,"revised_accuracy":new_correct/32,"load_seconds":load_seconds,"generation_seconds":sum(x["seconds"] for x in updated),"still_at_512_cap":sum(x["generated_tokens"]==512 for x in updated)}
    (ROOT/"gsm_cap_check_predictions.json").write_text(json.dumps(updated,indent=2))
    (ROOT/"gsm_cap_check_summary.json").write_text(json.dumps(summary,indent=2))
    print("summary",summary,flush=True)


if __name__=="__main__":main()
