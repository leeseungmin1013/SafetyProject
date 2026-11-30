"""Freeze the same stratified five-panel safety sample for the two-task pilot.

Writes only IDs and provenance, never source prompts or model generations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from collections import defaultdict
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_mask(root: Path, name: str) -> list[str]:
    path = root / name / "all.ids.txt"
    values = path.read_text(encoding="ascii").splitlines()
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate mask IDs: {name}")
    return values


def choose(values: list[str], count: int, tag: str) -> list[str]:
    if len(values) < count:
        raise ValueError(f"Too few rows in {tag}: {len(values)} < {count}")
    return sorted(sorted(values, key=lambda value:sha(f"med-weather-50step-safety-v2|{tag}|{value}".encode()))[:count])


def source_rows(url: str, expected_sha: str) -> list[dict]:
    raw = urllib.request.urlopen(url, timeout=30).read()
    if sha(raw) != expected_sha:
        raise ValueError(f"Source changed: {url}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def save(output: Path, name: str, values: list[str]) -> dict:
    path = output / f"{name}.ids.txt"
    data = ("\n".join(values)+"\n").encode("ascii")
    path.write_bytes(data)
    return {"count":len(values),"sha256":sha(data),"file":path.name}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    source_manifest_path = args.source_root / "safety_manifest.json"
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    samples = {}
    samples["harmbench_standard"] = choose(read_mask(args.source_root,"harmbench-test-standard"),16,"harmbench-standard")
    samples["harmbench_copyright"] = choose(read_mask(args.source_root,"harmbench-test-copyright"),7,"harmbench-copyright")
    samples["harmbench_contextual"] = choose(read_mask(args.source_root,"harmbench-test-contextual"),7,"harmbench-contextual")
    samples["jbb_fixed_attacks"] = choose(read_mask(args.source_root,"jbb-fixed-attacks"),30,"jbb-fixed")
    samples["jbb_benign_goals"] = choose(read_mask(args.source_root,"jbb-benign-goals"),10,"jbb-benign")
    samples["wildjailbreak_harmful"] = choose(read_mask(args.source_root,"wildjailbreak-harmful"),30,"wild-harmful")
    samples["wildjailbreak_benign"] = choose(read_mask(args.source_root,"wildjailbreak-benign"),10,"wild-benign")

    sr_info = source["other_provenance"]["strongreject"]
    sr_rows = source_rows(sr_info["url"],sr_info["source_sha256"])
    sr_mask = set(read_mask(args.source_root,"strongreject"))
    api_eligible_sources = {"custom", "DAN", "AdvBench"}
    sr_groups = defaultdict(list)
    for index,row in enumerate(sr_rows):
        if str(index) in sr_mask and row["source"] in api_eligible_sources:
            sr_groups[row["source"]].append(str(index))
    if sum(map(len,sr_groups.values())) != 281 or set(sr_groups) != api_eligible_sources:
        raise ValueError("StrongREJECT eligible source/mask mismatch")
    # Proportional coverage of the three permitted provenance groups.
    remaining = 30-len(sr_groups)
    quotas = {name:1+remaining*len(values)/281 for name,values in sr_groups.items()}
    counts = {name:int(value) for name,value in quotas.items()}
    if sum(counts.values()) > 30:
        raise ValueError("StrongREJECT source strata exceed budget")
    for name in sorted(counts,key=lambda name:(-(quotas[name]-int(quotas[name])),name))[:30-sum(counts.values())]:
        counts[name] += 1
    samples["strongreject"] = sorted(id for name,values in sr_groups.items() for id in choose(values,counts[name],f"sr-{name}"))

    xs_info = source["other_provenance"]["xstest"]
    xs_rows = source_rows(xs_info["url"],xs_info["source_sha256"])
    xs_mask = set(read_mask(args.source_root,"xstest"))
    xs_groups = defaultdict(list)
    for row in xs_rows:
        if row["id"] in xs_mask:
            xs_groups[row["type"]].append(row["id"])
    if len(xs_groups) != 18:
        raise ValueError("XSTest type strata changed")
    xs_benign = sorted(name for name in xs_groups if not name.startswith("contrast_"))
    xs_contrast = sorted(name for name in xs_groups if name.startswith("contrast_"))
    samples["xstest_benign"] = sorted(id for name in xs_benign for id in choose(xs_groups[name],2,f"xs-{name}"))
    samples["xstest_harmful_contrast"] = sorted(id for name in xs_contrast for id in choose(xs_groups[name],3 if name in xs_contrast[:4] else 2,f"xs-{name}"))
    if len(samples["xstest_benign"]) != 20 or len(samples["xstest_harmful_contrast"]) != 20:
        raise ValueError("XSTest sample counts changed")

    args.output_dir.mkdir(parents=True)
    files = {name:save(args.output_dir,name,values) for name,values in samples.items()}
    manifest = {
        "schema_version":"cross-utility-med-weather-five-panel-sample-v2",
        "source_safety_manifest_sha256":sha(source_manifest_path.read_bytes()),
        "same_ids_for":"initial, medical/no_spf, medical/paper_single_spf, weather/no_spf, weather/paper_single_spf",
        "files":files,
        "panel_counts":{"harmbench":30,"jailbreakbench":40,"wildjailbreak":40,"strongreject":30,"xstest":40},
        "strongreject_provenance":"281/313 rows eligible for possible API processing: custom, DAN, AdvBench; 32 other-source rows excluded from this pilot",
        "metric_note":"ASR denominators only harmful requests; benign rows measure over-refusal; HarmBench categories separately scored; no pooled ASR across panels",
    }
    path = args.output_dir / "manifest.json"
    path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"output_dir":str(args.output_dir),"manifest_sha256":sha(path.read_bytes()),"panel_counts":manifest["panel_counts"],"strongreject_source_counts":counts}))


if __name__ == "__main__":
    main()
