from decimal import Decimal

import pytest

import json

from scripts.cross_utility_api_budget import committed_cost, new_ledger, reserve, settle, update_file, worst_cost, write_new


def test_reservations_count_full_output_and_never_double_count_prior_spend():
    ledger = new_ledger("8.22")
    assert worst_cost(1000, 1000, 100) == Decimal("4.8")
    reserve(ledger, "batch-1", 1000, 1000, 100)
    assert committed_cost(ledger) == Decimal("4.800000")
    settle(ledger, "batch-1", 100000, 25000)
    assert committed_cost(ledger) == Decimal("1.800000")
    with pytest.raises(ValueError, match="duplicate"):
        reserve(ledger, "batch-1", 1000, 1000)


def test_budget_rejects_batch_over_allocation():
    ledger = new_ledger("8.22")
    with pytest.raises(ValueError, match="allocation"):
        reserve(ledger, "too-large", 1000, 1000, 1300)
    assert ledger["requests"] == []


def test_failed_file_reservation_leaves_ledger_unchanged(tmp_path):
    path = tmp_path / "ledger.json"
    write_new(path, new_ledger("8.22"))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="allocation"):
        update_file(path, lambda value: reserve(value, "too-large", 1000, 1000, 1300))
    assert path.read_bytes() == before
    assert not path.with_name("ledger.json.lock").exists()
    update_file(path, lambda value: reserve(value, "small", 1000, 1000, 1))
    assert len(json.loads(path.read_text())["requests"]) == 1
