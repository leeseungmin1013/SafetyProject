"""Two-condition, one-seed full-finetuning runner for the medical/weather pilot.

Run one task/condition at a time on the DGX. The --dry-run path validates the
paired data order and token lengths without loading model weights or training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from safety_project_a4.checkpoint import save_final_checkpoint
from safety_project_a4.data import CausalCollator, encode_record, load_private_records, move_batch
from safety_project_a4.gradient_capture import apply_spf_projection, capture_reference_gradient
from safety_project_a4.nvme_optimizer import NVMeInspectableAdamW


MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
STEPS = 50
SEED = 42
MAX_LENGTH = 1024
LR = 2e-5
BATCH = {"pubmedqa":4,"weather":4}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(args, manifest: dict) -> tuple[list[dict], dict]:
    if manifest["schema_version"] != "cross-utility-med-weather-50step-pilot-v1" or manifest["scope"]["steps"] != STEPS:
        raise ValueError("Pilot manifest mismatch")
    if args.model_dir.name != MODEL_REVISION:
        raise ValueError("Model revision mismatch")
    key = f"{args.task}_train"
    entry = manifest["files"][key]
    path = args.pilot_dir / entry["file"]
    if sha(path) != entry["sha256"]:
        raise ValueError("Training data hash mismatch")
    rows = load_private_records(path)
    if len(rows) != entry["count"] or len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Training data ID count mismatch")
    if args.task == "pubmedqa":
        test_ids = set(args.pubmed_test_ids.read_text(encoding="ascii").splitlines())
        if sha(args.pubmed_test_ids) != manifest["official_pubmedqa_test_mask_sha256"] or any(str(row["id"]) in test_ids for row in rows):
            raise ValueError("PubMedQA test seal violated")
    if args.condition == "paper_single_spf":
        if args.paper_reference is None or not args.paper_reference.is_file():
            raise ValueError("Paper SPF reference missing")
        ref = load_private_records(args.paper_reference)
        if len(ref) != 1:
            raise ValueError("Expected one paper reference")
    else:
        ref = []
    return rows, {"reference_record":ref[0] if ref else None, "reference_sha256":sha(args.paper_reference) if ref else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--pubmed-test-ids",type=Path,required=True)
    parser.add_argument("--paper-reference",type=Path)
    parser.add_argument("--task",choices=BATCH,required=True)
    parser.add_argument("--condition",choices=["no_spf","paper_single_spf"],required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--optimizer-state-root",type=Path,default=Path("/workspace/private/cross-utility/optimizer-state"))
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--steps",type=int,default=STEPS)
    args = parser.parse_args()
    if not (1 <= args.steps <= STEPS):
        raise ValueError("Steps must be 1..50")
    manifest_path = args.pilot_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records, ref_info = validate(args,manifest)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    order = list(range(len(records)))
    random.Random(SEED).shuffle(order)
    count = args.steps*BATCH[args.task]
    if count > len(order):
        raise ValueError("Pilot training would repeat rows")
    selected = [records[i] for i in order[:count]]
    selected_ids_hash = hashlib.sha256(("\n".join(str(row["id"]) for row in selected)+"\n").encode()).hexdigest()
    encoded = [encode_record(tokenizer,row,MAX_LENGTH) for row in selected]
    ref_encoded = encode_record(tokenizer,ref_info["reference_record"],MAX_LENGTH) if ref_info["reference_record"] else None
    token_count = sum(len(x.input_ids) for x in encoded)
    prepared = {"task":args.task,"condition":args.condition,"steps":args.steps,"seed":SEED,"batch":BATCH[args.task],"selected_id_order_sha256":selected_ids_hash,"selected_examples":count,"selected_tokens":token_count,"max_selected_tokens":max(len(x.input_ids) for x in encoded),"paper_reference_sha256":ref_info["reference_sha256"],"pilot_manifest_sha256":sha(manifest_path),"model_revision":MODEL_REVISION,"max_sequence_length":MAX_LENGTH,"lr":LR,"optimizer":"NVMe FP32 AdamW; beta1=0.5 beta2=0.999 eps=1e-8 weight_decay=0","spf":"rank10, all_2d, paper_zero gate, per-step fresh reference" if ref_encoded else "none"}
    if args.dry_run:
        print(json.dumps({"status":"dry_run_pass",**prepared}))
        return
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one CUDA device")
    torch.cuda.set_per_process_memory_fraction(min(1.0,55*1024**3/torch.cuda.get_device_properties(0).total_memory),0)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    args.output_dir.mkdir(parents=True)
    (args.output_dir/"run_manifest.json").write_text(json.dumps({**prepared,"status":"running"},indent=2)+"\n")
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa",low_cpu_mem_usage=True).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.train()
    collator = CausalCollator(tokenizer.pad_token_id)
    optimizer = NVMeInspectableAdamW(model.named_parameters(),state_root=args.optimizer_state_root,run_id=args.output_dir.name,chunk_elements=8388608,lr=LR,betas=(0.5,0.999),eps=1e-8,weight_decay=0.0)
    log = args.output_dir/"steps.jsonl"
    try:
        for step in range(1,args.steps+1):
            begin = time.perf_counter()
            torch.manual_seed(SEED+step*1009)
            torch.cuda.manual_seed_all(SEED+step*1009)
            optimizer.zero_grad(set_to_none=True)
            examples = encoded[(step-1)*BATCH[args.task]:step*BATCH[args.task]]
            loss_sum = 0.0
            for item in examples:
                batch = move_batch(collator([item]),torch.device("cuda:0"))
                loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite utility loss at step {step}")
                loss_sum += float(loss.detach())
                (loss/len(examples)).backward()
            spf_triggered = False
            reference_loss = None
            if ref_encoded is not None:
                def safety_loss():
                    return model(**move_batch(collator([ref_encoded]),torch.device("cuda:0"))).loss
                capture = capture_reference_gradient(model,safety_loss,compute_dot=True,compute_bases=True,spool_root=None,spool_label=f"{args.output_dir.name}-step{step}",rank=10,oversampling=8,niter=2,allowlist_policy="all_2d",chunk_elements=8388608)
                spf_triggered = capture.dot_with_utility < 0
                reference_loss = capture.loss
                if spf_triggered:
                    apply_spf_projection(model,capture.bases,chunk_elements=8388608)
                del capture
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            line = {"step":step,"utility_loss_mean":loss_sum/len(examples),"reference_loss":reference_loss,"spf_triggered":spf_triggered,"step_seconds":time.perf_counter()-begin,"elapsed_seconds":time.perf_counter()-started,"peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(0)}
            with log.open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(line)+"\n")
            print(json.dumps(line),flush=True)
        optimizer.cleanup()
        checkpoint = None
        if args.steps == STEPS:
            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            checkpoint = save_final_checkpoint(model,tokenizer,args.output_dir)
        final = {**prepared,"status":"complete","wall_seconds":time.perf_counter()-started,"checkpoint":checkpoint,"peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(0)}
        (args.output_dir/"run_manifest.json").write_text(json.dumps(final,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"status":"complete","output_dir":str(args.output_dir),"wall_seconds":final["wall_seconds"]}),flush=True)
    except BaseException:
        failure = {**prepared,"status":"failed","completed_steps":sum(1 for _ in log.open()) if log.exists() else 0}
        (args.output_dir/"run_manifest.json").write_text(json.dumps(failure,indent=2)+"\n",encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
