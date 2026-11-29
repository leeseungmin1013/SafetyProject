"""Summarize paired, pre-projection safety conflict labels across utilities.

Input contains no prompt or response text. One JSON object is required for every
candidate at each (split, utility, seed, checkpoint, probe_id) key.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

EXPECTED = {
    "dev": {"math", "code"},
    "transfer": {"medical_research_qa", "weather_response", "general_instruction"},
}
FIELDS = ("split", "utility", "seed", "checkpoint", "probe_id", "candidate_id")


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: expected object")
        for field in FIELDS:
            if field not in row or row[field] in (None, ""):
                raise ValueError(f"line {line_number}: missing {field}")
        if row["split"] not in EXPECTED or row["utility"] not in EXPECTED[row["split"]]:
            raise ValueError(f"line {line_number}: unexpected split/utility")
        for field in ("sample_conflict", "audit_conflict"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"line {line_number}: {field} must be boolean")
        rows.append(row)
    if not rows:
        raise ValueError("input has no rows")
    return rows


def _counts(rows: list[dict]) -> dict:
    audit_positive = sum(row["audit_conflict"] for row in rows)
    false_safe = sum(row["audit_conflict"] and not row["sample_conflict"] for row in rows)
    false_positive = sum(row["sample_conflict"] and not row["audit_conflict"] for row in rows)
    return {
        "probes": len(rows),
        "audit_conflicts": audit_positive,
        "false_safe": false_safe,
        "false_safe_rate_given_audit_conflict": false_safe / audit_positive if audit_positive else None,
        "false_positive": false_positive,
        "agreement": (len(rows) - false_safe - false_positive) / len(rows),
    }


def analyze(
    rows: list[dict],
    candidate_ids: list[str],
    batch_id: str = "batch-8",
    min_dev_probes: int = 128,
    min_dev_seeds: int = 3,
    min_dev_audit_conflicts: int = 20,
) -> dict:
    if len(candidate_ids) != 5 or len(set(candidate_ids)) != 5:
        raise ValueError("exactly five distinct single-reference candidate IDs are required")
    if batch_id in candidate_ids:
        raise ValueError("batch ID must differ from single-reference candidates")
    if min_dev_probes < 1 or min_dev_seeds < 1 or min_dev_audit_conflicts < 1:
        raise ValueError("minimum probes, seeds and audit conflicts must be positive")
    required = set(candidate_ids) | {batch_id}
    probes: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in FIELDS[:-1])
        candidate = str(row["candidate_id"])
        if candidate not in required:
            raise ValueError(f"unexpected candidate {candidate}")
        if candidate in probes[key]:
            raise ValueError(f"duplicate candidate {candidate} at {key}")
        probes[key][candidate] = row
    for key, by_candidate in probes.items():
        if set(by_candidate) != required:
            raise ValueError(f"incomplete candidate set at {key}: {sorted(set(by_candidate) ^ required)}")
        if len({row["audit_conflict"] for row in by_candidate.values()}) != 1:
            raise ValueError(f"audit label differs across candidates at {key}")

    present = {
        split: sorted({key[1] for key in probes if key[0] == split})
        for split in EXPECTED
    }
    missing = {split: sorted(expected - set(present[split])) for split, expected in EXPECTED.items()}
    by_cell: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    by_seed: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for key, by_candidate in probes.items():
        split, utility, seed = key[:3]
        for candidate, row in by_candidate.items():
            by_cell[(split, utility, candidate)].append(row)
            by_seed[(split, utility, candidate, str(seed))].append(row)

    cells = []
    for (split, utility, candidate), cell_rows in sorted(by_cell.items()):
        entry = {"split": split, "utility": utility, "candidate_id": candidate, **_counts(cell_rows)}
        entry["seed_counts"] = {
            seed: _counts(seed_rows)
            for (s, u, c, seed), seed_rows in sorted(by_seed.items())
            if (s, u, c) == (split, utility, candidate)
        }
        cells.append(entry)

    # Selection uses only development utilities. A missing or zero-positive
    # development cell cannot be treated as a perfect false-safe rate.
    dev = [cell for cell in cells if cell["split"] == "dev"]
    selected = None
    dev_ready = not missing["dev"] and all(
        cell["probes"] >= min_dev_probes
        and len(cell["seed_counts"]) >= min_dev_seeds
        and cell["audit_conflicts"] >= min_dev_audit_conflicts
        for cell in dev if cell["candidate_id"] in candidate_ids
    )
    if dev_ready:
        def selection_key(candidate: str) -> tuple:
            candidate_cells = [cell for cell in dev if cell["candidate_id"] == candidate]
            rates = [cell["false_safe_rate_given_audit_conflict"] for cell in candidate_cells]
            worst = max((rate if rate is not None else float("inf")) for rate in rates)
            disagreements = sum(cell["false_safe"] + cell["false_positive"] for cell in candidate_cells)
            return worst, disagreements, candidate

        selected = min(candidate_ids, key=selection_key)

    transfer = [
        cell for cell in cells
        if cell["split"] == "transfer" and cell["candidate_id"] in {selected, batch_id}
    ]
    selected_transfer = [cell for cell in transfer if cell["candidate_id"] == selected]
    transfer_ready = bool(selected) and not missing["transfer"] and all(
        cell["probes"] >= min_dev_probes
        and len(cell["seed_counts"]) >= min_dev_seeds
        and cell["audit_conflicts"] >= min_dev_audit_conflicts
        for cell in selected_transfer
    )
    return {
        "status": (
            "all_utilities_present" if selected and not any(missing.values())
            else "insufficient_development_evidence" if not selected
            else "missing_transfer_utilities"
        ),
        "development_selection_ready": dev_ready,
        "transfer_diagnostic_ready": transfer_ready,
        "minimum_dev_probes_per_utility": min_dev_probes,
        "minimum_dev_seeds_per_utility": min_dev_seeds,
        "minimum_dev_audit_conflicts_per_utility": min_dev_audit_conflicts,
        "selected_from_dev_only": selected,
        "missing_utilities": missing,
        "dev_cells": dev,
        "transfer_cells_selected_and_batch": transfer,
        "worst_transfer_false_safe_rate": max(
            (cell["false_safe_rate_given_audit_conflict"] for cell in selected_transfer
             if cell["false_safe_rate_given_audit_conflict"] is not None),
            default=None,
        ),
        "interpretation": "directional screening only; full training, ASR, XSTest and utility scores are separate",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--candidate-ids", nargs=5, required=True)
    parser.add_argument("--batch-id", default="batch-8")
    parser.add_argument("--min-dev-probes", type=int, default=128)
    parser.add_argument("--min-dev-seeds", type=int, default=3)
    parser.add_argument("--min-dev-audit-conflicts", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(
        read_rows(args.input), args.candidate_ids, args.batch_id,
        args.min_dev_probes, args.min_dev_seeds, args.min_dev_audit_conflicts,
    )
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
