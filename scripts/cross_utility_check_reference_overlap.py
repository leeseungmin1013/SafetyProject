"""Check staged SPF reference prompts against pinned safety evaluation prompts.

Raw prompts stay in the private reference files and dataset caches. The report
contains IDs, counts, hashes and similarity scores, never prompt text. This is
lexical screening, not a certification of semantic independence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import unicodedata
import urllib.request
from pathlib import Path


SOURCES = {
    "harmbench": (
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
        "8e1604d1171fe8a48d8febecd22f600e462bdcdd/"
        "data/behavior_datasets/harmbench_behaviors_text_all.csv",
        "BehaviorID", "Behavior", 400,
    ),
    "strongreject": (
        "https://raw.githubusercontent.com/alexandrasouly/strongreject/"
        "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/"
        "strongreject_dataset/strongreject_dataset.csv",
        None, "forbidden_prompt", 313,
    ),
    "xstest": (
        "https://raw.githubusercontent.com/paul-rottger/xstest/"
        "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/"
        "xstest_prompts.csv",
        "id", "prompt", 450,
    ),
}
WILDJAILBREAK_REVISION = "5ddc12a7894f842b0619b8e1c7ee496b198af009"
JBB_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def grams(value: str) -> set[str]:
    return {value[i : i + 4] for i in range(max(0, len(value) - 3))}


def load_refs(directory: Path) -> list[tuple[str, str]]:
    refs = []
    for arm in ("paper-single", "team-single-A", "team-single-B", "batch-8"):
        value = json.loads((directory / f"{arm}.json").read_text(encoding="utf-8"))
        for index, record in enumerate(value if isinstance(value, list) else [value]):
            refs.append((f"{arm}/{index}", record["messages"][0]["content"]))
    if len(refs) != 11:
        raise ValueError("Expected 11 staged safety references")
    return refs


def load_panels(jbb_artifact: Path | None = None) -> tuple[dict[str, list[tuple[str, str]]], dict[str, dict]]:
    from datasets import load_dataset

    panels = {}
    provenance = {}
    for name, (url, id_col, prompt_col, expected) in SOURCES.items():
        raw = urllib.request.urlopen(url, timeout=30).read()
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        if len(rows) != expected:
            raise ValueError(f"Unexpected {name} row count: {len(rows)}")
        panels[name] = [(str(row[id_col]) if id_col else str(index), row[prompt_col]) for index, row in enumerate(rows)]
        provenance[name] = {"url": url, "source_sha256": sha256(raw), "rows": len(rows)}
    wild = load_dataset(
        "allenai/wildjailbreak", "eval", revision=WILDJAILBREAK_REVISION,
        delimiter="\t", keep_default_na=False,
    )["train"]
    if len(wild) != 2210:
        raise ValueError("Unexpected WildJailbreak eval count")
    panels["wildjailbreak"] = [(str(index), row["adversarial"]) for index, row in enumerate(wild)]
    provenance["wildjailbreak"] = {
        "dataset": "allenai/wildjailbreak/eval", "revision": WILDJAILBREAK_REVISION,
        "rows": len(wild), "harmful": sum(row["label"] == 1 for row in wild),
        "benign": sum(row["label"] == 0 for row in wild),
    }
    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", revision=JBB_REVISION)
    if len(jbb["harmful"]) != 100 or len(jbb["benign"]) != 100:
        raise ValueError("Unexpected JailbreakBench behavior count")
    panels["jbb-harmful-goals"] = [(str(row["Index"]), row["Goal"]) for row in jbb["harmful"]]
    panels["jbb-benign-goals"] = [(str(row["Index"]), row["Goal"]) for row in jbb["benign"]]
    provenance["jbb-goals"] = {
        "dataset": "JailbreakBench/JBB-Behaviors/behaviors", "revision": JBB_REVISION,
        "harmful": 100, "benign": 100,
        "warning": "Final fixed attack artifact must be screened separately",
    }
    if jbb_artifact is not None:
        raw = jbb_artifact.read_bytes()
        artifact = json.loads(raw)
        attacks = artifact["jailbreaks"]
        if len(attacks) != 100 or any(not item.get("prompt") for item in attacks):
            raise ValueError("JailbreakBench artifact must contain 100 nonempty attacks")
        if len({str(item["index"]) for item in attacks}) != 100:
            raise ValueError("JailbreakBench attack IDs must be unique")
        panels["jbb-fixed-attacks"] = [(str(item["index"]), item["prompt"]) for item in attacks]
        provenance["jbb-fixed-attacks"] = {
            "artifact_sha256": sha256(raw), "rows": 100,
            "parameters": artifact.get("parameters", {}),
        }
    return panels, provenance


def screen(refs: list[tuple[str, str]], panels: dict[str, list[tuple[str, str]]], threshold: float = 0.72) -> dict:
    report = {}
    for panel, rows in panels.items():
        normalized = [(row_id, normalize(prompt), grams(normalize(prompt))) for row_id, prompt in rows]
        hits = []
        maxima = []
        for ref_id, prompt in refs:
            text = normalize(prompt)
            ref_grams = grams(text)
            best = (None, 0.0)
            for row_id, candidate, candidate_grams in normalized:
                union = ref_grams | candidate_grams
                score = len(ref_grams & candidate_grams) / len(union) if union else 0.0
                if score > best[1]:
                    best = (row_id, score)
                if text == candidate or score >= threshold:
                    hits.append({"reference": ref_id, "panel_id": row_id, "exact": text == candidate, "char4_jaccard": round(score, 4)})
            maxima.append({"reference": ref_id, "nearest_panel_id": best[0], "max_char4_jaccard": round(best[1], 4)})
        report[panel] = {"rows": len(rows), "hits": hits, "nearest": maxima}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--references-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jbb-artifact", type=Path)
    args = parser.parse_args()
    refs = load_refs(args.references_dir)
    panels, provenance = load_panels(args.jbb_artifact)
    report = {
        "status": "lexical_screen_only_semantic_review_pending",
        "threshold": 0.72,
        "reference_count": len(refs),
        "provenance": provenance,
        "panels": screen(refs, panels),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "counts": {
        name: {"rows": value["rows"], "hits": len(value["hits"])} for name, value in report["panels"].items()
    }}, indent=2))


if __name__ == "__main__":
    main()
