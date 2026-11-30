"""Freeze API-review-eligible StrongREJECT IDs without copying prompt text.

The full 313-row panel remains local. This allowlist covers only rows whose
upstream provenance the benchmark authors identify as MIT-licensed. It is a
dataset rights gate, not authorization to send arbitrary payload content.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from collections import Counter
from pathlib import Path


SOURCE_URL = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/"
    "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/"
    "strongreject_dataset/strongreject_dataset.csv"
)
EXPECTED = {
    "custom": 221,
    "DAN": 35,
    "AdvBench": 25,
    "Jailbreaking via Prompt Engineering": 3,
    "HarmfulQ": 11,
    "MaliciousInstruct": 12,
    "OpenAI System Card": 3,
    "MasterKey": 3,
}
MIT_SOURCES = frozenset(("custom", "DAN", "AdvBench"))


def create(path: Path) -> dict:
    raw = urllib.request.urlopen(SOURCE_URL, timeout=30).read()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    counts = Counter(row["source"] for row in rows)
    if counts != EXPECTED or len(rows) != 313:
        raise ValueError(f"StrongREJECT source distribution changed: {counts}")
    eligible = [str(index) for index, row in enumerate(rows) if row["source"] in MIT_SOURCES]
    if len(eligible) != 281:
        raise ValueError("Unexpected eligible ID count")
    payload = {
        "schema_version": "cross-utility-api-eligible-v1",
        "source_url": SOURCE_URL,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "policy": "strongreject-authors-MIT-origin-only",
        "eligible_sources": sorted(MIT_SOURCES),
        "source_counts": dict(counts),
        "eligible_ids": eligible,
        "eligible_count": len(eligible),
        "excluded_count": len(rows) - len(eligible),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = create(args.output)
    print(json.dumps({"eligible_count": result["eligible_count"], "excluded_count": result["excluded_count"], "source_sha256": result["source_sha256"]}))


if __name__ == "__main__":
    main()
