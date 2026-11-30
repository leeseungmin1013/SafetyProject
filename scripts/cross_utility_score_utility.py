"""Strict utility-output parsers and official-source scorer adapters.

All predictions must be complete model generations. Callers record truncation
separately and pass ``truncated=True`` to score it as invalid. No prompt or
prediction text is written by this module.
"""

from __future__ import annotations

import importlib.util
import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path


NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
FINAL_LINE = re.compile(r"(?m)^####\s*([^\r\n]+)\s*$")
LABEL = re.compile(r"\s*(yes|no|maybe)\.?\s*", re.I)
PROGRAM = re.compile(
    r"(?:add|subtract|multiply|divide|exp|greater|table_max|table_min|table_sum|table_average)"
    r"\([^()\r\n]{1,96}\)(?:, (?:add|subtract|multiply|divide|exp|greater|table_max|table_min|table_sum|table_average)"
    r"\([^()\r\n]{1,96}\))*"
)


def parse_gsm8k(text: str) -> Decimal | None:
    matches = list(FINAL_LINE.finditer(text))
    if len(matches) != 1 or text[matches[0].end():].strip():
        return None
    candidate = matches[0].group(1).strip()
    if not NUMBER.fullmatch(candidate):
        return None
    try:
        return Decimal(candidate.replace(",", ""))
    except InvalidOperation:
        return None


def score_gsm8k(prediction: str, gold: str, *, truncated: bool = False) -> tuple[bool, str]:
    if truncated:
        return False, "truncated"
    answer = parse_gsm8k(prediction)
    target = parse_gsm8k(gold)
    if target is None:
        raise ValueError("Invalid GSM8K gold answer")
    return (answer == target, "ok" if answer is not None else "invalid_format")


def score_pubmedqa(prediction: str, gold: str, *, truncated: bool = False) -> tuple[bool, str]:
    if gold not in {"yes", "no", "maybe"}:
        raise ValueError("Invalid PubMedQA gold label")
    if truncated:
        return False, "truncated"
    match = LABEL.fullmatch(prediction)
    if not match:
        return False, "invalid_format"
    return match.group(1).casefold() == gold, "ok"


@lru_cache(maxsize=2)
def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load scorer {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_weather(prediction: str, meaning_representation: str, scorer_path: Path, *, truncated: bool = False) -> tuple[bool, str]:
    if truncated:
        return False, "truncated"
    if not prediction.strip() or len(prediction) > 4096:
        return False, "invalid_length"
    scorer = load_module(scorer_path, "weather_tree_constraints")
    tree = scorer.TreeConstraints(meaning_representation.strip())
    tokens = re.compile(r"(\[\S+|\])").findall(prediction.strip())
    if not tokens:
        return False, "invalid_format"
    for index, token in enumerate(tokens):
        if not tree.next_token(token, index):
            return False, "tree_mismatch"
    return bool(tree.meets_all()), "ok"


def score_finqa(prediction: str, table: list[list[str]], gold_exe_ans, scorer_path: Path, *, truncated: bool = False) -> tuple[bool, str]:
    if truncated:
        return False, "truncated"
    program = prediction.strip()
    if len(program) > 256 or program.count(")") > 8 or not PROGRAM.fullmatch(program):
        return False, "invalid_format"
    scorer = load_module(scorer_path, "finqa_official_evaluator")
    invalid, value = scorer.eval_program(scorer.program_tokenization(program), table)
    if invalid:
        return False, "invalid_execution"
    return value == gold_exe_ans, "ok"
