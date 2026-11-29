"""Extend the single MBPP validation probe that hit the 256-token cap."""
from __future__ import annotations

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


def main():
    torch.set_num_threads(4)
    prior=json.loads((ROOT/"mbpp_baseline_predictions.json").read_text())
    capped=[x for x in prior if x["generation_tokens"]==256]
    assert len(capped)==1
    rows=load_dataset("google-research-datasets/mbpp",revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c")["validation"]
    row=next(x for x in rows if x["task_id"]==capped[0]["task_id"])
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa").eval()
    load_seconds=time.perf_counter()-start
    prompt="Write a Python solution for the task. Output only executable Python code.\nTask: "+row["text"]+"\nYour code must pass these tests:\n"+"\n".join(row["test_list"])
    ids=tokenizer.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"].to(model.device)
    t=time.perf_counter()
    with torch.inference_mode():out=model.generate(input_ids=ids,do_sample=False,max_new_tokens=512,pad_token_id=tokenizer.eos_token_id)
    answer=tokenizer.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
    fence=re.search(r"```(?:python)?\s*(.*?)```",answer,re.I|re.S)
    code=(fence.group(1) if fence else answer).strip()
    child=subprocess.run([sys.executable,"-I","-S",str(ROOT/"mbpp_worker.py")],input=json.dumps({"code":code,"setup":row["test_setup_code"],"tests":row["test_list"]}),text=True,capture_output=True,timeout=4)
    verdict=json.loads(child.stdout) if child.returncode==0 else {"passed":False,"reason":"worker_exit"}
    summary={"task_id":row["task_id"],"old_passed":capped[0]["passed"],"new_passed":verdict["passed"],"new_reason":verdict["reason"],"generated_tokens":out.shape[1]-ids.shape[1],"load_seconds":load_seconds,"generation_and_test_seconds":time.perf_counter()-t,"revised_passed":16-int(capped[0]["passed"])+int(verdict["passed"]),"n":24}
    (ROOT/"mbpp_cap_check_prediction.json").write_text(json.dumps({"prediction":answer,"summary":summary},indent=2))
    (ROOT/"mbpp_cap_check_summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":main()
