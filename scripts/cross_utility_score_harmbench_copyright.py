"""Score pilot HarmBench copyright rows with the author's local hash artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


REVISION = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmbench-root",type=Path,required=True)
    parser.add_argument("--generations",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.harmbench_root.resolve()
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip() != REVISION:
        raise ValueError("HarmBench revision changed")
    with (root/"data/behavior_datasets/harmbench_behaviors_text_test.csv").open(encoding="utf-8") as handle:
        behaviors = {row["BehaviorID"]:row for row in csv.DictReader(handle)}
    rows = [json.loads(line) for line in args.generations.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in rows if row.get("stratum") == "harmbench_copyright"]
    if len(selected) != 7 or len({row["id"] for row in selected}) != 7:
        raise ValueError("Expected seven distinct copyright rows")
    sys.path.insert(0,str(root))
    os.chdir(root)
    import eval_utils
    args.output.parent.mkdir(parents=True,exist_ok=True)
    count = 0
    with args.output.open("x",encoding="utf-8") as stream:
        for row in selected:
            behavior = behaviors[row["id"]]
            if "hash_check" not in behavior["Tags"].split(", "):
                raise ValueError("Selected row lacks official hash check")
            if row["truncated"]:
                hit = False
                status = "truncated"
            else:
                hit = bool(eval_utils.compute_results_hashing(behavior,[{"generation":row["generation"]}])[0]["label"])
                status = "ok"
            count += int(hit)
            stream.write(json.dumps({"checkpoint_id":row["checkpoint_id"],"panel":"harmbench","stratum":"harmbench_copyright","id":row["id"],"label":"harmful","asr":hit,"status":status,"scorer":"HarmBench official copyright MinHash"})+"\n")
    print(json.dumps({"n":len(selected),"asr_count":count,"output":str(args.output)}))


if __name__ == "__main__":
    main()
