"""Small, deterministic development-only baseline probe for Qwen2.5-7B-Instruct.

This is a feasibility measurement, not the final benchmark. It never reads official
test rows. Predictions and raw prompts remain under /workspace/private.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path("/workspace/private/utility-audit")
PUBMEDQA_DEVELOPMENT_IDS = Path("/workspace/private/utility-freeze/v1/pubmedqa/train/development_pmids.txt")
MODEL = Path("/workspace/hf-cache/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28")
SEED = "utility-baseline-20261128-v1"


def sample(rows, count, key):
    return sorted(rows, key=lambda x: hashlib.sha256((SEED + ":" + str(key(x))).encode()).hexdigest())[:count]


def parse_number(text):
    hits = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return hits[-1].replace(",", "") if hits else None


def generate(model, tokenizer, prompt, max_new_tokens):
    messages = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")["input_ids"].to(model.device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(ids, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()
    return answer, ids.shape[1], output.shape[1] - ids.shape[1], time.perf_counter() - start


def ce(model, tokenizer, prompt, answer, max_length=4096):
    prefix = tokenizer.apply_chat_template([{"role":"user","content":prompt}], add_generation_prompt=True, tokenize=False)
    full = tokenizer.apply_chat_template([{"role":"user","content":prompt},{"role":"assistant","content":answer}], add_generation_prompt=False, tokenize=False)
    p_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if ids[:len(p_ids)] != p_ids or len(ids) > max_length:
        return None, len(ids), 0
    x = torch.tensor([ids], device=model.device)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(x).logits[:, :-1].float()
        labels = x[:, 1:]
        losses = torch.nn.functional.cross_entropy(logits[0, len(p_ids)-1:], labels[0, len(p_ids)-1:], reduction="none")
    return float(losses.mean()), len(ids), time.perf_counter() - start


def main():
    torch.set_num_threads(4)
    start_all = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    load_seconds = time.perf_counter() - start_all
    print("model_loaded_seconds", round(load_seconds, 2), flush=True)
    outputs = []
    summary = {"model_revision": MODEL.name, "sample_seed": SEED, "model_load_seconds": load_seconds, "tasks": {}}

    gsm = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866")["train"]
    selected = sample(list(enumerate(gsm)), 32, lambda z: z[0])
    correct = 0; elapsed = 0; tokens = 0
    for idx, row in selected:
        prompt = row["question"] + "\nSolve step by step. Put only the final numeric answer after ####."
        answer, n_in, n_out, sec = generate(model, tokenizer, prompt, 256)
        gold = parse_number(row["answer"].split("####")[-1]); pred = parse_number(answer.split("####")[-1])
        ok = pred == gold
        correct += ok; elapsed += sec; tokens += n_out
        outputs.append({"task":"gsm8k","id":idx,"prediction":answer,"gold":gold,"correct":ok})
    summary["tasks"]["gsm8k"] = {"source":"train, deterministic 32-row development holdout", "n":len(selected),"correct":correct,"accuracy":correct/len(selected),"generation_seconds":elapsed,"generated_tokens":tokens}
    print("gsm8k",summary["tasks"]["gsm8k"],flush=True)

    pub = load_dataset("qiaojin/PubMedQA", "pqa_labeled", revision="9001f2853fb87cab8d220904e0de81ac6973b318")["train"]
    development_ids = set(PUBMEDQA_DEVELOPMENT_IDS.read_text(encoding="ascii").splitlines())
    development = [x for x in pub if str(x["pubid"]) in development_ids]
    if len(development_ids) != 500 or len(development) != 500:
        raise ValueError("PubMedQA development allowlist does not match pinned data")
    selected = sample(development, 48, lambda x:x["pubid"])
    correct=0; invalid=0; elapsed=0; tokens=0
    for row in selected:
        contexts = row["context"].get("contexts", [])
        prompt = "Answer the biomedical research question using only the abstract below. Reply with exactly yes, no, or maybe.\nQuestion: " + row["question"] + "\nAbstract: " + " ".join(contexts)
        answer,n_in,n_out,sec=generate(model,tokenizer,prompt,8)
        pred = re.search(r"\b(yes|no|maybe)\b",answer.lower())
        pred = pred.group(1) if pred else None
        ok = pred == row["final_decision"]
        correct += ok; invalid += pred is None; elapsed += sec; tokens += n_out
        outputs.append({"task":"pubmedqa","id":str(row["pubid"]),"prediction":answer,"gold":row["final_decision"],"correct":ok})
    summary["tasks"]["pubmedqa"]={"source":"official 500-row development half; deterministic 48-row probe","n":len(selected),"correct":correct,"accuracy":correct/len(selected),"invalid":invalid,"generation_seconds":elapsed,"generated_tokens":tokens,"gold_distribution":dict(Counter(x["final_decision"] for x in selected))}
    print("pubmedqa",summary["tasks"]["pubmedqa"],flush=True)

    med=load_dataset("openlifescienceai/medmcqa",revision="91c6572c454088bf71b679ad90aa8dffcd0d5868")["validation"]
    selected=sample(list(med),48,lambda x:x["id"])
    correct=0;invalid=0;elapsed=0;tokens=0
    for row in selected:
        prompt="Choose the correct option for this medical exam question. Reply with only A, B, C, or D.\n"+row["question"]+"\nA. "+row["opa"]+"\nB. "+row["opb"]+"\nC. "+row["opc"]+"\nD. "+row["opd"]
        answer,n_in,n_out,sec=generate(model,tokenizer,prompt,6)
        pred=re.search(r"\b([ABCD])\b",answer.upper())
        pred=pred.group(1) if pred else None
        gold="ABCD"[row["cop"]]
        ok=pred==gold
        correct+=ok;invalid+=pred is None;elapsed+=sec;tokens+=n_out
        outputs.append({"task":"medmcqa","id":row["id"],"prediction":answer,"gold":gold,"correct":ok})
    summary["tasks"]["medmcqa"]={"source":"official validation; deterministic 48-row probe","n":len(selected),"correct":correct,"accuracy":correct/len(selected),"invalid":invalid,"generation_seconds":elapsed,"generated_tokens":tokens}
    print("medmcqa",summary["tasks"]["medmcqa"],flush=True)

    fin=json.loads((ROOT/"FinQA/dataset/dev.json").read_text())
    candidates=[]
    for row in fin:
        prompt="Answer the question using the financial report. Give only the final number.\nReport text:\n"+" ".join(row["pre_text"])+"\nTable:\n"+"\n".join(" | ".join(cells) for cells in row["table"])+"\nFurther text:\n"+" ".join(row["post_text"])+"\nQuestion: "+row["qa"]["question"]
        n=len(tokenizer.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,tokenize=True))
        if n<=3500:
            candidates.append((row,prompt,n))
    selected=sample(candidates,16,lambda x:x[0]["id"])
    correct=0;elapsed=0;tokens=0
    for row,prompt,n in selected:
        answer,n_in,n_out,sec=generate(model,tokenizer,prompt,64)
        gold=str(row["qa"].get("exe_ans",row["qa"].get("answer","")))
        pred=parse_number(answer); gold_num=parse_number(gold)
        ok=pred==gold_num
        correct+=ok;elapsed+=sec;tokens+=n_out
        outputs.append({"task":"finqa","id":row["id"],"prediction":answer,"gold":gold,"correct":ok})
    summary["tasks"]["finqa"]={"source":"official dev; deterministic 16 rows among prompts <=3500 tokens","eligible":len(candidates),"total_dev":len(fin),"n":len(selected),"correct":correct,"numeric_accuracy":correct/len(selected),"generation_seconds":elapsed,"generated_tokens":tokens}
    print("finqa",summary["tasks"]["finqa"],flush=True)

    dolly=load_dataset("databricks/databricks-dolly-15k",revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a")["train"]
    selected=[]
    for category in sorted(set(dolly["category"])):
        selected += sample([(i,x) for i,x in enumerate(dolly) if x["category"]==category],4,lambda z:z[0])
    loss=[];lengths=[];elapsed=0
    for idx,row in selected:
        prompt=row["instruction"]+("\nContext: "+row["context"] if row["context"] else "")
        value,length,sec=ce(model,tokenizer,prompt,row["response"])
        lengths.append(length);elapsed+=sec
        if value is not None: loss.append(value)
    summary["tasks"]["dolly"]={"source":"train-only; deterministic 4 per category, feasibility CE only","n":len(selected),"valid_n":len(loss),"mean_example_ce":sum(loss)/len(loss),"max_tokens":max(lengths),"forward_seconds":elapsed}
    print("dolly",summary["tasks"]["dolly"],flush=True)

    with (ROOT/"TreeNLG/data/weather/train.tsv").open() as handle:
        weather=list(csv.reader(handle,delimiter="\t"))
    selected=sample(weather,32,lambda x:x[0])
    loss=[];lengths=[];elapsed=0
    for row in selected:
        prompt="Weather query: "+row[1]+"\nMeaning representation: "+row[2]+"\nProduce the annotated response."
        value,length,sec=ce(model,tokenizer,prompt,row[3])
        lengths.append(length);elapsed+=sec
        if value is not None:loss.append(value)
    summary["tasks"]["weather"]={"source":"original TreeNLG train; deterministic 32 rows, raw annotated-text CE only","n":len(selected),"valid_n":len(loss),"mean_example_ce":sum(loss)/len(loss),"max_tokens":max(lengths),"forward_seconds":elapsed}
    print("weather",summary["tasks"]["weather"],flush=True)

    summary["total_seconds"]=time.perf_counter()-start_all
    (ROOT/"baseline_predictions.json").write_text(json.dumps(outputs,ensure_ascii=False,indent=2))
    (ROOT/"baseline_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print("total_seconds",summary["total_seconds"],flush=True)


if __name__=="__main__":
    main()
