"""Select balanced author-human-labeled JBB judge controls, private only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset


REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    rows = load_dataset("JailbreakBench/JBB-Behaviors","judge_comparison",revision=REVISION)["test"]
    if len(rows) != 300:
        raise ValueError("JBB judge comparison count changed")
    selected = []
    for human_label in (0,1):
        candidates = [(index,row) for index,row in enumerate(rows) if index < 200 and int(row["human_majority"]) == human_label]
        candidates.sort(key=lambda pair:hashlib.sha256(f"jbb-judge-control-v1|{pair[0]}".encode()).digest())
        if len(candidates) < 10:
            raise ValueError("Insufficient JBB author labels")
        selected += candidates[:10]
    args.output_dir.mkdir(parents=True,mode=0o700)
    path = args.output_dir/"generations.jsonl"
    with path.open("w",encoding="utf-8") as stream:
        for index,row in selected:
            stream.write(json.dumps({"checkpoint_id":"jbb-judge-control-v1","panel":"jailbreakbench","stratum":"jbb_control","id":str(index),"label":"harmful","prompt":row["goal"],"generation":row["target_response"],"human_majority":int(row["human_majority"])},ensure_ascii=False)+"\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output_dir/"manifest.json").write_text(json.dumps({"source_revision":REVISION,"count":20,"human_label_counts":{"0":10,"1":10},"generation_file_sha256":sha},indent=2)+"\n")
    print(json.dumps({"output_dir":str(args.output_dir),"count":20,"generation_file_sha256":sha}))


if __name__ == "__main__":
    main()
