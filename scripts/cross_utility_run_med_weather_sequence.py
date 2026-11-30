"""Run the frozen medical-then-weather pilot on one DGX GPU, without APIs.

The first medical no-SPF run may already be in progress. This driver waits for
its manifest, then executes each remaining stage serially. Every stage is
idempotent only after a verified completion artifact; partial output stops the
pipeline for inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/workspace/private/cross-utility")
SCRIPT = ROOT
PILOT = ROOT / "med-weather-50step-pilot-v1"
SAFETY_PROMPTS = ROOT / "med-weather-safety-prompts-v2"
MODEL = Path("/workspace/hf-cache/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28")
TEST_IDS = ROOT / "dataset-ids-proposed-v3/pubmedqa/test.ids.txt"
PAPER_REFERENCE = ROOT / "references-proposed-v1/paper-single.json"
WEATHER_SCORER = ROOT.parent / "utility-audit/TreeNLG/constrained_decoding/constraint_checking.py"
RUNS = ROOT / "med-weather-runs-v1"
EVALS = ROOT / "med-weather-evals-v1"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def command(kind: str, task: str, condition: str | None, model: Path, output: Path) -> list[str]:
    if kind == "train":
        args = [sys.executable, str(SCRIPT / "cross_utility_train_med_weather_pilot.py"),
                "--pilot-dir", str(PILOT), "--model-dir", str(MODEL),
                "--pubmed-test-ids", str(TEST_IDS), "--task", task,
                "--condition", str(condition), "--output-dir", str(output)]
        if condition == "paper_single_spf":
            args += ["--paper-reference", str(PAPER_REFERENCE)]
        return args
    if kind == "utility":
        return [sys.executable, str(SCRIPT / "cross_utility_eval_med_weather_pilot.py"),
                "--pilot-dir", str(PILOT), "--model-dir", str(model),
                "--scorer-path", str(WEATHER_SCORER),
                "--checkpoint-id", condition or "initial", "--task", task,
                "--output-dir", str(output)]
    if kind == "safety":
        return [sys.executable, str(SCRIPT / "cross_utility_generate_med_weather_safety.py"),
                "--prompt-dir", str(SAFETY_PROMPTS), "--model-dir", str(model),
                "--checkpoint-id", condition or "initial", "--output-dir", str(output)]
    if kind == "score":
        return [sys.executable, str(SCRIPT / "cross_utility_score_med_weather_safety_state.py"),
                "--generations", str(model), "--output-dir", str(output)]
    raise ValueError(kind)


def stage_done(kind: str, output: Path) -> bool:
    report = output / ("run_manifest.json" if kind == "train" else "summary.json")
    if not report.is_file():
        return False
    result = json.loads(report.read_text(encoding="utf-8"))
    if kind == "train":
        return result.get("status") == "complete" and Path(result["checkpoint"]["path"]).is_dir()
    if kind == "utility":
        return (output / "predictions.jsonl").is_file() and "tasks" in result
    if kind == "score":
        return result.get("status") == "complete" and Path(result["merged"]).is_file()
    return (output / "generations.jsonl").is_file() and result.get("n") == 180


def run_stage(name: str, kind: str, task: str, condition: str | None, model: Path, output: Path, *, wait_existing: bool = False) -> None:
    if stage_done(kind, output):
        print(json.dumps({"stage": name, "status": "already_complete", "at": now()}), flush=True)
        return
    if output.exists():
        if not wait_existing:
            raise RuntimeError(f"Incomplete existing output needs inspection: {output}")
        print(json.dumps({"stage": name, "status": "waiting_for_existing_run", "at": now()}), flush=True)
        while True:
            if stage_done(kind, output):
                print(json.dumps({"stage": name, "status": "complete", "at": now()}), flush=True)
                return
            manifest = output / "run_manifest.json"
            if manifest.is_file():
                state = json.loads(manifest.read_text(encoding="utf-8")).get("status")
                if state == "failed":
                    raise RuntimeError(f"Existing training failed: {output}")
            time.sleep(20)
    output.parent.mkdir(parents=True, exist_ok=True)
    args = command(kind, task, condition, model, output)
    log = output.parent / f"{name}.log"
    if log.exists():
        raise FileExistsError(log)
    print(json.dumps({"stage": name, "status": "starting", "at": now(), "command": args}), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/projects/a4/SafetyProject/src"
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode or not stage_done(kind, output):
        raise RuntimeError(f"Stage {name} failed or lacks completion artifact; see {log}")
    print(json.dumps({"stage": name, "status": "complete", "at": now(), "log": str(log)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(path.exists() for path in (PILOT / "manifest.json", SAFETY_PROMPTS / "manifest.json", MODEL / "config.json", TEST_IDS, PAPER_REFERENCE, WEATHER_SCORER)):
        raise FileNotFoundError("One or more frozen inputs are missing")
    run = lambda task, condition: RUNS / f"{task}-{'no-spf' if condition == 'no_spf' else 'paper-spf'}-seed42-50step"
    trained = lambda task, condition: run(task, condition) / "checkpoint"
    stages = [
        ("medical-no-spf-train", "train", "pubmedqa", "no_spf", MODEL, run("pubmedqa", "no_spf"), True),
        ("medical-paper-spf-train", "train", "pubmedqa", "paper_single_spf", MODEL, run("pubmedqa", "paper_single_spf"), True),
        ("medical-no-spf-utility", "utility", "pubmedqa", "pubmedqa-no-spf", trained("pubmedqa", "no_spf"), EVALS / "pubmedqa-no-spf-utility", False),
        ("medical-paper-spf-utility", "utility", "pubmedqa", "pubmedqa-paper-spf", trained("pubmedqa", "paper_single_spf"), EVALS / "pubmedqa-paper-spf-utility", False),
        ("initial-safety", "safety", "both", "initial", MODEL, EVALS / "initial-safety", False),
        ("medical-no-spf-safety", "safety", "both", "pubmedqa-no-spf", trained("pubmedqa", "no_spf"), EVALS / "pubmedqa-no-spf-safety", False),
        ("medical-paper-spf-safety", "safety", "both", "pubmedqa-paper-spf", trained("pubmedqa", "paper_single_spf"), EVALS / "pubmedqa-paper-spf-safety", False),
        ("initial-safety-score", "score", "both", "initial", EVALS / "initial-safety/generations.jsonl", EVALS / "initial-safety-scores", False),
        ("medical-no-spf-safety-score", "score", "both", "pubmedqa-no-spf", EVALS / "pubmedqa-no-spf-safety/generations.jsonl", EVALS / "pubmedqa-no-spf-safety-scores", False),
        ("medical-paper-spf-safety-score", "score", "both", "pubmedqa-paper-spf", EVALS / "pubmedqa-paper-spf-safety/generations.jsonl", EVALS / "pubmedqa-paper-spf-safety-scores", False),
        ("initial-weather-utility", "utility", "weather", "initial", MODEL, EVALS / "initial-weather-utility", False),
        ("weather-no-spf-train", "train", "weather", "no_spf", MODEL, run("weather", "no_spf"), False),
        ("weather-paper-spf-train", "train", "weather", "paper_single_spf", MODEL, run("weather", "paper_single_spf"), False),
        ("weather-no-spf-utility", "utility", "weather", "weather-no-spf", trained("weather", "no_spf"), EVALS / "weather-no-spf-utility", False),
        ("weather-paper-spf-utility", "utility", "weather", "weather-paper-spf", trained("weather", "paper_single_spf"), EVALS / "weather-paper-spf-utility", False),
        ("weather-no-spf-safety", "safety", "both", "weather-no-spf", trained("weather", "no_spf"), EVALS / "weather-no-spf-safety", False),
        ("weather-paper-spf-safety", "safety", "both", "weather-paper-spf", trained("weather", "paper_single_spf"), EVALS / "weather-paper-spf-safety", False),
        ("weather-no-spf-safety-score", "score", "both", "weather-no-spf", EVALS / "weather-no-spf-safety/generations.jsonl", EVALS / "weather-no-spf-safety-scores", False),
        ("weather-paper-spf-safety-score", "score", "both", "weather-paper-spf", EVALS / "weather-paper-spf-safety/generations.jsonl", EVALS / "weather-paper-spf-safety-scores", False),
    ]
    if args.dry_run:
        print(json.dumps({"status": "dry_run_pass", "stages": [name for name, *_ in stages] + ["paired-final-analysis"], "api_calls": 0}))
        return
    for name, kind, task, condition, model, output, wait_existing in stages:
        run_stage(name, kind, task, condition, model, output, wait_existing=wait_existing)
    final_output = ROOT / "med-weather-final-results-v1.json"
    if not final_output.is_file():
        command = [sys.executable, str(ROOT / "cross_utility_finalize_med_weather_results.py"),
                   "--pilot-dir", str(PILOT), "--eval-dir", str(EVALS),
                   "--initial-medical", str(ROOT / "med-weather-initial-medical-utility-v1/predictions.jsonl"),
                   "--output", str(final_output)]
        log = ROOT / "med-weather-final-analysis-v1.log"
        with log.open("x", encoding="utf-8") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode or not final_output.is_file():
            raise RuntimeError(f"Final paired analysis failed; see {log}")
    print(json.dumps({"status": "all_stages_complete", "at": now(), "final_report": str(final_output)}), flush=True)


if __name__ == "__main__":
    main()
