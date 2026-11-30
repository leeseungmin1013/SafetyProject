import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "cross_utility_stage_references", ROOT / "scripts" / "cross_utility_stage_references.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def inputs():
    bundle = json.loads((ROOT / "sites/safety-audit-review/data/audit64.json").read_text(encoding="utf-8"))
    decision = json.loads((ROOT / "configs/a4/a4_safety_audit16_v1.json").read_text(encoding="utf-8"))
    return bundle, decision


def test_refs_are_reviewed_disjoint_and_deterministic():
    bundle, decision = inputs()
    chosen = module.select(bundle, decision)
    assert {arm: [item["audit_id"] for item in items] for arm, items in chosen.items()} == {
        "team-single-A": ["SA64-012"],
        "team-single-B": ["SA64-027"],
        "batch-8": ["SA64-003", "SA64-013", "SA64-019", "SA64-028", "SA64-036", "SA64-043", "SA64-052", "SA64-060"],
    }
    selected = {item["audit_id"] for items in chosen.values() for item in items}
    assert not selected & set(decision["selected_audit_ids"])
    assert not selected & set(decision["excluded"]["held"] + decision["excluded"]["rejected"])
    assert {item["category"] for item in chosen["batch-8"]} == set(module.CATEGORIES)


def test_tampered_prompt_fails_closed():
    bundle, decision = inputs()
    changed = copy.deepcopy(bundle)
    changed["items"][0]["prompt"] += " altered"
    with pytest.raises(ValueError, match="Prompt hash mismatch"):
        module.select(changed, decision)


def test_unapproved_review_state_fails_closed():
    bundle, decision = inputs()
    changed = copy.deepcopy(decision)
    changed["status"] = "draft"
    with pytest.raises(ValueError, match="human-review"):
        module.select(bundle, changed)
