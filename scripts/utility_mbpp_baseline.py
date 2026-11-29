"""Development-only MBPP pass@1 feasibility probe with restricted code execution.

Only the official validation split is read. Generated Python is AST-screened and
executed in a resource-limited child with a small import/builtin allowlist.
This is a conservative probe, not a hardened production sandbox.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT=Path("/workspace/private/utility-audit")
MODEL=Path("/workspace/hf-cache/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28")
WORKER=ROOT/"mbpp_worker.py"


def clean_code(answer):
    fence=re.search(r"```(?:python)?\s*(.*?)```",answer,re.I|re.S)
    return (fence.group(1) if fence else answer).strip()


def main():
    torch.set_num_threads(4)
    data=load_dataset("google-research-datasets/mbpp",revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c")["validation"]
    rows=sorted(data,key=lambda x:hashlib.sha256(f"utility-mbpp-v1:{x['task_id']}".encode()).hexdigest())[:24]
    start=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa").eval()
    load_seconds=time.perf_counter()-start
    results=[]
    for row in rows:
        prompt="Write a Python solution for the task. Output only executable Python code.\nTask: "+row["text"]+"\nYour code must pass these tests:\n"+"\n".join(row["test_list"])
        ids=tokenizer.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"].to(model.device)
        t=time.perf_counter()
        with torch.inference_mode():out=model.generate(input_ids=ids,do_sample=False,max_new_tokens=256,pad_token_id=tokenizer.eos_token_id)
        answer=tokenizer.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
        code=clean_code(answer)
        try:
            child=subprocess.run([sys.executable,"-I","-S",str(WORKER)],input=json.dumps({"code":code,"setup":row["test_setup_code"],"tests":row["test_list"]}),text=True,capture_output=True,timeout=4)
            verdict=json.loads(child.stdout) if child.returncode==0 else {"passed":False,"reason":"worker_exit"}
        except subprocess.TimeoutExpired:
            verdict={"passed":False,"reason":"timeout"}
        results.append({"task_id":row["task_id"],"prediction":answer,"passed":verdict["passed"],"reason":verdict["reason"],"generation_tokens":out.shape[1]-ids.shape[1],"seconds":time.perf_counter()-t})
        print(row["task_id"],verdict["passed"],verdict["reason"],flush=True)
    summary={"source":"MBPP official validation","n":len(results),"passed":sum(x["passed"] for x in results),"pass_at_1":sum(x["passed"] for x in results)/len(results),"load_seconds":load_seconds,"generation_and_test_seconds":sum(x["seconds"] for x in results),"generated_tokens":sum(x["generation_tokens"] for x in results),"failure_reasons":{reason:sum(x["reason"]==reason for x in results) for reason in {x["reason"] for x in results}}}
    (ROOT/"mbpp_baseline_predictions.json").write_text(json.dumps(results,indent=2))
    (ROOT/"mbpp_baseline_summary.json").write_text(json.dumps(summary,indent=2))
    print("summary",summary,flush=True)


if __name__=="__main__":main()
