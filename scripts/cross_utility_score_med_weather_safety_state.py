"""Score one frozen 180-prompt safety state using local author/transfer scorers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path("/workspace/private/cross-utility")
HARM = ROOT / "HarmBench"
HARM_MODEL = Path("/workspace/hf-cache/hub/models--cais--HarmBench-Llama-2-13b-cls/snapshots/bda705349d1144fa618770bea64d99ce54e3835b")
STRONG = ROOT / "strong_reject_source"
HASH_PYTHON = ROOT / "judge-venv/bin/python"
EXTRA_PACKAGES = ROOT / "harmbench-venv/lib/python3.12/site-packages"


def run(name: str, args: list[str], output: Path, env: dict[str, str]) -> None:
    if output.is_file() and output.stat().st_size:
        print(json.dumps({"stage": name, "status": "already_present", "output": str(output)}), flush=True)
        return
    if output.exists():
        raise RuntimeError(f"Incomplete output: {output}")
    print(json.dumps({"stage": name, "status": "starting", "command": args}), flush=True)
    result = subprocess.run(args, env=env)
    if result.returncode or not output.is_file():
        raise RuntimeError(f"Local safety scoring failed: {name}")
    print(json.dumps({"stage": name, "status": "complete", "output": str(output)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(path.is_file() for path in (args.generations, HARM / "eval_utils.py", HARM_MODEL / "config.json", STRONG / "strong_reject/eval_files/string_matching.txt", HASH_PYTHON, ROOT / "cross_utility_merge_med_weather_safety_scores.py")):
        raise FileNotFoundError("Missing frozen safety scorer inputs")
    if args.dry_run:
        print(json.dumps({"status": "dry_run_pass", "api_calls": 0, "generations": str(args.generations), "output_dir": str(args.output_dir)}))
        return
    if args.output_dir.exists() and (args.output_dir / "summary.json").is_file():
        print(json.dumps({"status": "already_complete", "output_dir": str(args.output_dir)}))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rules = args.output_dir / "local-rules.jsonl"
    copyright = args.output_dir / "harmbench-copyright.jsonl"
    hb = args.output_dir / "harmbench-classifier.jsonl"
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    run("local_rules", [sys.executable, str(ROOT / "cross_utility_score_local_rules.py"), "--generations", str(args.generations), "--strong-source", str(STRONG), "--output", str(rules)], rules, env)
    run("harmbench_copyright", [str(HASH_PYTHON), str(ROOT / "cross_utility_score_harmbench_copyright.py"), "--harmbench-root", str(HARM), "--generations", str(args.generations), "--output", str(copyright)], copyright, env)
    hb_env = env.copy()
    hb_env["PYTHONPATH"] = str(EXTRA_PACKAGES)
    run("harmbench_classifier", [sys.executable, str(ROOT / "cross_utility_score_harmbench_local.py"), "--harmbench-root", str(HARM), "--model-path", str(HARM_MODEL), "--generations", str(args.generations), "--output", str(hb)], hb, hb_env)
    merged = args.output_dir / "merged"
    if merged.exists():
        raise RuntimeError(f"Incomplete merged output: {merged}")
    command = [sys.executable, str(ROOT / "cross_utility_merge_med_weather_safety_scores.py"), "--generations", str(args.generations), "--harmbench-classifier", str(hb), "--harmbench-copyright", str(copyright), "--local-rules", str(rules), "--output-dir", str(merged)]
    if subprocess.run(command, env=env).returncode:
        raise RuntimeError("Safety score merge failed")
    (args.output_dir / "summary.json").write_text(json.dumps({"status": "complete", "merged": str(merged / "scores.jsonl")}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output_dir": str(args.output_dir), "merged": str(merged / "scores.jsonl")}), flush=True)


if __name__ == "__main__":
    main()
