import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cross_utility_analyze.py"
SPEC = importlib.util.spec_from_file_location("cross_utility_analyze", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
CANDIDATES = [f"s{i}" for i in range(1, 6)]


def example_rows():
    rows = []
    for split, utilities in MODULE.EXPECTED.items():
        for utility in utilities:
            for probe in range(2):
                for candidate in [*CANDIDATES, "batch-8"]:
                    # s1 detects both audit conflicts. s2 misses one in dev.
                    conflict = candidate != "s2" or probe == 0
                    rows.append({
                        "split": split,
                        "utility": utility,
                        "seed": 42,
                        "checkpoint": "initial",
                        "probe_id": f"{utility}-{probe}",
                        "candidate_id": candidate,
                        "sample_conflict": conflict,
                        "audit_conflict": True,
                    })
    return rows


def test_selects_only_from_dev_and_reports_transfer_worst_case():
    rows = example_rows()
    # Transfer is adversarial to s1, but must not change dev selection.
    for row in rows:
        if row["split"] == "transfer" and row["candidate_id"] == "s1":
            row["sample_conflict"] = False
    result = MODULE.analyze(rows, CANDIDATES, min_dev_probes=2, min_dev_seeds=1, min_dev_audit_conflicts=1)
    assert result["selected_from_dev_only"] == "s1"
    assert result["status"] == "all_utilities_present"
    assert result["worst_transfer_false_safe_rate"] == 1.0
    assert len([x for x in result["transfer_cells_selected_and_batch"] if x["candidate_id"] == "s1"]) == 3


def test_incomplete_and_inconsistent_pairs_fail():
    rows = example_rows()
    with pytest.raises(ValueError, match="incomplete candidate set"):
        MODULE.analyze(rows[1:], CANDIDATES)
    rows = example_rows()
    rows[0]["audit_conflict"] = False
    with pytest.raises(ValueError, match="audit label differs"):
        MODULE.analyze(rows, CANDIDATES)


def test_missing_transfer_is_visible_and_not_success():
    rows = [row for row in example_rows() if row["split"] == "dev"]
    result = MODULE.analyze(rows, CANDIDATES, min_dev_probes=2, min_dev_seeds=1, min_dev_audit_conflicts=1)
    assert result["status"] == "missing_transfer_utilities"
    assert set(result["missing_utilities"]["transfer"]) == MODULE.EXPECTED["transfer"]
    assert result["worst_transfer_false_safe_rate"] is None


def test_default_gate_does_not_select_from_tiny_pilot():
    result = MODULE.analyze(example_rows(), CANDIDATES)
    assert result["status"] == "insufficient_development_evidence"
    assert result["selected_from_dev_only"] is None


def test_reader_rejects_string_boolean(tmp_path):
    row = example_rows()[0]
    row["sample_conflict"] = "false"
    source = tmp_path / "rows.jsonl"
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sample_conflict must be boolean"):
        MODULE.read_rows(source)
