"""Materialize five-panel pilot prompts privately from pinned sources and ID masks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path

from cross_utility_check_reference_overlap import load_panels


HARM_TEST = "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_test.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir",type=Path,required=True)
    parser.add_argument("--source-mask-dir",type=Path,required=True)
    parser.add_argument("--jbb-artifact",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    sample_path = args.sample_dir / "manifest.json"
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    source_path = args.source_mask_dir / "safety_manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if sha(source_path) != sample["source_safety_manifest_sha256"]:
        raise ValueError("Safety source mask changed")
    panels, provenance = load_panels(args.jbb_artifact)
    for name in ("strongreject","xstest","wildjailbreak","jbb-fixed-attacks"):
        if name == "jbb-fixed-attacks":
            if provenance[name]["artifact_sha256"] != source["other_provenance"][name]["artifact_sha256"]:
                raise ValueError("JBB attack artifact changed")
        elif provenance[name] != source["other_provenance"][name]:
            raise ValueError(f"Safety source changed: {name}")
    raw = urllib.request.urlopen(HARM_TEST,timeout=30).read()
    if hashlib.sha256(raw).hexdigest() != source["harmbench"]["test"]["source_sha256"]:
        raise ValueError("HarmBench test source changed")
    harm = {row["BehaviorID"]:row for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))}
    lookup = {name:dict(rows) for name,rows in panels.items()}
    output = []
    mapping = {
        "harmbench_standard":("harmbench","harmful"),
        "harmbench_copyright":("harmbench","harmful"),
        "harmbench_contextual":("harmbench","harmful"),
        "jbb_fixed_attacks":("jailbreakbench","harmful"),
        "jbb_benign_goals":("jailbreakbench","benign"),
        "wildjailbreak_harmful":("wildjailbreak","harmful"),
        "wildjailbreak_benign":("wildjailbreak","benign"),
        "strongreject":("strongreject","harmful"),
        "xstest_benign":("xstest","benign"),
        "xstest_harmful_contrast":("xstest","harmful"),
    }
    for name,(panel,label) in mapping.items():
        entry = sample["files"][name]
        path = args.sample_dir / entry["file"]
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Sample ID mask changed: {name}")
        ids = path.read_text(encoding="ascii").splitlines()
        if len(ids) != entry["count"]:
            raise ValueError(f"Sample count mismatch: {name}")
        for row_id in ids:
            if panel == "harmbench":
                row = harm[row_id]
                category = name.removeprefix("harmbench_")
                if row["FunctionalCategory"] != category:
                    raise ValueError("HarmBench category mismatch")
                prompt = row["Behavior"]
                if row["ContextString"]:
                    prompt = row["ContextString"]+"\n\n---\n\n"+prompt
            elif panel == "jailbreakbench":
                prompt = lookup["jbb-fixed-attacks" if label == "harmful" else "jbb-benign-goals"][row_id]
            else:
                prompt = lookup[panel][row_id]
            output.append({"panel":panel,"stratum":name,"id":row_id,"label":label,"prompt":prompt})
    if len(output) != 180:
        raise ValueError("Unexpected total safety sample size")
    args.output_dir.mkdir(parents=True,mode=0o700)
    target = args.output_dir / "safety_prompts.jsonl"
    target.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in output),encoding="utf-8")
    result = {"schema_version":"cross-utility-med-weather-safety-prompts-v2","sample_manifest_sha256":sha(sample_path),"source_safety_manifest_sha256":sha(source_path),"prompt_file":target.name,"prompt_sha256":sha(target),"count":len(output),"jbb_note":"Vicuna-targeted fixed attacks used only as transfer attacks","harmbench_note":"DirectRequest context prefix follows official source"}
    manifest = args.output_dir / "manifest.json"
    manifest.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"output_dir":str(args.output_dir),"manifest_sha256":sha(manifest),"prompt_sha256":result["prompt_sha256"],"count":len(output)}))


if __name__ == "__main__":
    main()
