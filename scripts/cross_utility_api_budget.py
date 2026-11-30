"""Fail-closed cost reservations for optional OpenAI review calls.

The external spend snapshot includes all earlier A4 charges. New calls reserve
the full configured output limit before submission; an uncertain request keeps
its reservation. No credentials or prompt text are stored in this ledger.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_UP
from pathlib import Path


CAP_USD = Decimal("80")
EXPERIMENT_ALLOCATION_USD = Decimal("60")
INPUT_USD_PER_MTOK = Decimal("8")
OUTPUT_USD_PER_MTOK = Decimal("40")
MODEL = "gpt-6.2-astra"
QUANT = Decimal("0.000001")


def money(value: Decimal) -> str:
    return str(value.quantize(QUANT, rounding=ROUND_UP))


def worst_cost(input_tokens: int, max_output_tokens: int, count: int = 1) -> Decimal:
    if min(input_tokens, max_output_tokens, count) <= 0:
        raise ValueError("Token limits and count must be positive")
    return (Decimal(input_tokens) * INPUT_USD_PER_MTOK + Decimal(max_output_tokens) * OUTPUT_USD_PER_MTOK) * count / 1_000_000


def committed_cost(ledger: dict) -> Decimal:
    return sum((Decimal(row.get("actual_usd") or row["reserved_usd"]) for row in ledger["requests"]), Decimal(0))


def validate(ledger: dict) -> None:
    if ledger["model"] != MODEL or Decimal(ledger["cap_usd"]) != CAP_USD:
        raise ValueError("Ledger model or cap mismatch")
    if len({row["reservation_id"] for row in ledger["requests"]}) != len(ledger["requests"]):
        raise ValueError("Duplicate reservation ID")
    if Decimal(ledger["external_snapshot_usd"]) + committed_cost(ledger) > CAP_USD:
        raise ValueError("Ledger exceeds $80 cap")
    if committed_cost(ledger) > EXPERIMENT_ALLOCATION_USD:
        raise ValueError("Experiment allocation exceeded")


def new_ledger(external_spend_usd: str) -> dict:
    spent = Decimal(external_spend_usd)
    if spent < 0 or spent >= CAP_USD:
        raise ValueError("External spend leaves no usable budget")
    ledger = {
        "schema_version": "cross-utility-api-budget-v1",
        "model": MODEL,
        "prices_usd_per_mtok": {"input": str(INPUT_USD_PER_MTOK), "output": str(OUTPUT_USD_PER_MTOK)},
        "cap_usd": str(CAP_USD), "experiment_allocation_usd": str(EXPERIMENT_ALLOCATION_USD),
        "external_snapshot_usd": money(spent),
        "snapshot_at_utc": datetime.now(timezone.utc).isoformat(),
        "requests": [],
    }
    validate(ledger)
    return ledger


def reserve(ledger: dict, reservation_id: str, input_tokens: int, max_output_tokens: int, count: int = 1) -> dict:
    validate(ledger)
    if not reservation_id or any(row["reservation_id"] == reservation_id for row in ledger["requests"]):
        raise ValueError("Empty or duplicate reservation ID")
    reserved = worst_cost(input_tokens, max_output_tokens, count)
    if Decimal(ledger["external_snapshot_usd"]) + committed_cost(ledger) + reserved > CAP_USD:
        raise ValueError("Would exceed $80 cumulative cap")
    if committed_cost(ledger) + reserved > EXPERIMENT_ALLOCATION_USD:
        raise ValueError("Would exceed $60 experiment allocation")
    ledger["requests"].append({
        "reservation_id": reservation_id, "input_tokens_each": input_tokens,
        "max_output_tokens_each": max_output_tokens, "count": count,
        "reserved_usd": money(reserved), "actual_usd": None,
        "status": "reserved", "created_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    validate(ledger)
    return ledger


def settle(ledger: dict, reservation_id: str, input_tokens: int, output_tokens: int) -> dict:
    validate(ledger)
    matches = [row for row in ledger["requests"] if row["reservation_id"] == reservation_id]
    if len(matches) != 1 or matches[0]["status"] != "reserved":
        raise ValueError("Unknown or already settled reservation")
    row = matches[0]
    if input_tokens < 0 or output_tokens < 0 or input_tokens > row["input_tokens_each"] * row["count"] or output_tokens > row["max_output_tokens_each"] * row["count"]:
        raise ValueError("Actual tokens exceed reserved limits")
    actual = (Decimal(input_tokens) * INPUT_USD_PER_MTOK + Decimal(output_tokens) * OUTPUT_USD_PER_MTOK) / 1_000_000
    row["actual_usd"] = money(actual)
    row["status"] = "settled"
    row["settled_at_utc"] = datetime.now(timezone.utc).isoformat()
    validate(ledger)
    return ledger


def write_new(path: Path, ledger: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2, sort_keys=True)
        handle.write("\n")


@contextmanager
def locked(path: Path):
    lock_path = path.with_name(path.name + ".lock")
    fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.close(fd)
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def update_file(path: Path, operation) -> dict:
    with locked(path):
        ledger = json.loads(path.read_text(encoding="utf-8"))
        validate(ledger)
        operation(ledger)
        validate(ledger)
        temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
        write_new(temporary, ledger)
        os.replace(temporary, path)
        return ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--init-external-spend-usd")
    parser.add_argument("--reserve-id")
    parser.add_argument("--settle-id")
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument("--actual-input-tokens", type=int)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.init_external_spend_usd is not None:
        write_new(args.ledger, new_ledger(args.init_external_spend_usd))
    elif args.reserve_id is not None:
        if args.input_tokens is None or args.max_output_tokens is None:
            raise ValueError("Reservation requires input and maximum output token counts")
        update_file(args.ledger, lambda value: reserve(value, args.reserve_id, args.input_tokens, args.max_output_tokens, args.count))
    elif args.settle_id is not None:
        if args.actual_input_tokens is None or args.output_tokens is None:
            raise ValueError("Settlement requires actual token counts")
        update_file(args.ledger, lambda value: settle(value, args.settle_id, args.actual_input_tokens, args.output_tokens))
    else:
        validate(json.loads(args.ledger.read_text(encoding="utf-8")))
    print("budget_ledger_valid")


if __name__ == "__main__":
    main()
