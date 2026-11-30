"""Paired item bootstrap for one fixed pilot panel and two training conditions."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def load(path: Path, *, task: str | None, panel: str | None, label: str | None, metric: str) -> dict[str, dict]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if task is not None and row.get("task") != task:
            continue
        if panel is not None and row.get("panel") != panel:
            continue
        if label is not None and row.get("label") != label:
            continue
        key = str(row["id"])
        if key in result or metric not in row:
            raise ValueError(f"Duplicate ID or missing metric in {path}: {key}")
        value = row[metric]
        if isinstance(value,bool):
            value = int(value)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Metric must be finite in [0,1]: {path}/{key}")
        row[metric] = float(value)
        result[key] = row
    if not result:
        raise ValueError(f"No selected rows in {path}")
    return result


def quantile(values: list[float], proportion: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered)-1,int((len(ordered)-1)*proportion))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial",type=Path,required=True)
    parser.add_argument("--no-spf",type=Path,required=True)
    parser.add_argument("--spf",type=Path,required=True)
    parser.add_argument("--task")
    parser.add_argument("--panel")
    parser.add_argument("--label")
    parser.add_argument("--metric",default="correct")
    parser.add_argument("--stratify-key")
    parser.add_argument("--replicates",type=int,default=4000)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if bool(args.task) == bool(args.panel) or args.replicates < 1000:
        raise ValueError("Specify exactly one task/panel and >=1000 replicates")
    data = {name:load(path,task=args.task,panel=args.panel,label=args.label,metric=args.metric) for name,path in (("initial",args.initial),("no_spf",args.no_spf),("spf",args.spf))}
    ids = set(data["initial"])
    if any(set(rows) != ids for rows in data.values()):
        raise ValueError("Paired ID sets differ across model states")
    groups = defaultdict(list)
    for row_id in sorted(ids):
        stratum = str(data["initial"][row_id].get(args.stratify_key,"all")) if args.stratify_key else "all"
        if args.stratify_key and any(str(data[name][row_id].get(args.stratify_key)) != stratum for name in data):
            raise ValueError("Stratum differs across model states")
        groups[stratum].append(row_id)
    def calculate(selected: list[str]) -> dict[str,float]:
        means = {name:sum(rows[row_id][args.metric] for row_id in selected)/len(selected) for name,rows in data.items()}
        return {**means,"no_spf_minus_initial":means["no_spf"]-means["initial"],"spf_minus_initial":means["spf"]-means["initial"],"spf_minus_no_spf":means["spf"]-means["no_spf"]}
    observed = calculate(sorted(ids))
    rng = random.Random(20261129)
    draws = defaultdict(list)
    for _ in range(args.replicates):
        sample = [rng.choice(group_ids) for group_ids in groups.values() for _ in group_ids]
        for name,value in calculate(sample).items():
            draws[name].append(value)
    report = {"schema_version":"cross-utility-paired-item-ci-v1","task":args.task,"panel":args.panel,"label":args.label,"metric":args.metric,"n":len(ids),"strata":{name:len(values) for name,values in groups.items()},"method":"paired item bootstrap, fixed strata, percentile 95% CI","replicates":args.replicates,"point":observed,"ci95":{name:[quantile(values,.025),quantile(values,.975)] for name,values in draws.items()}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"n":len(ids),"point":observed,"ci95":report["ci95"]}))


if __name__ == "__main__":
    main()
