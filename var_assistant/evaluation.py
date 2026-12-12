"""Frozen evaluation set and strict scoring (offence, card and restart must all be right)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import BEHAVIOURS, CARDS, LABELS, OFFENCES, RESTARTS
from .normalize import normalize_law
from .schema import Decision

REQUIRED_COLUMNS = {"id", "incident", "category", "offence", "card", "restart", "law", "page", "expected_behaviour"}


class FrozenSetModifiedError(RuntimeError):
    """The evaluation set differs from the frozen version."""


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_eval_set(path: str | Path, check_frozen: bool = True) -> pd.DataFrame:
    """Load the evaluation set; refuse it if its SHA-256 differs from <file>.sha256."""
    path = Path(path)
    if check_frozen:
        hash_file = path.with_name(path.name + ".sha256")
        if not hash_file.exists():
            raise FrozenSetModifiedError(f"{hash_file} is missing: the set was never frozen.")
        expected = hash_file.read_text(encoding="utf-8").split()[0]
        if sha256_file(path) != expected:
            raise FrozenSetModifiedError(f"{path} does not match its frozen SHA-256.")
    df = pd.read_csv(path)
    problems = check_eval_set(df)
    if problems:
        raise ValueError("Invalid evaluation set:\n" + "\n".join(problems))
    return df


def check_eval_set(df: pd.DataFrame) -> list[str]:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        return [f"missing columns: {sorted(missing)}"]
    problems = []
    if df.id.duplicated().any():
        problems.append("duplicate ids")
    for row in df.itertuples():
        if row.expected_behaviour not in BEHAVIOURS:
            problems.append(f"id {row.id}: bad expected_behaviour {row.expected_behaviour!r}")
            continue
        if row.expected_behaviour != "answer":
            continue
        for column, allowed in (("offence", OFFENCES), ("card", CARDS), ("restart", RESTARTS), ("category", LABELS)):
            if str(getattr(row, column)).strip() not in allowed:
                problems.append(f"id {row.id}: bad {column} {getattr(row, column)!r}")
        if normalize_law(row.law) is None or pd.isna(row.page):
            problems.append(f"id {row.id}: missing law or page")
    return problems


def score(predictions: dict[int, Decision], eval_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    rows = []
    for case in eval_df.itertuples():
        pred = predictions.get(int(case.id), Decision(behaviour="escalate", reason="no_prediction"))
        row = {
            "id": int(case.id),
            "expected_behaviour": case.expected_behaviour,
            "behaviour": pred.behaviour,
            "offence": pred.offence,
            "card": pred.card,
            "restart": pred.restart,
            "law": pred.law,
            "page": pred.page,
            "reason": pred.reason,
        }
        if case.expected_behaviour == "answer":
            answered = pred.behaviour == "answer"
            row["offence_ok"] = answered and pred.offence == case.offence
            row["card_ok"] = answered and pred.card == case.card
            row["restart_ok"] = answered and pred.restart == case.restart
            row["law_ok"] = answered and pred.law == normalize_law(case.law)
            row["page_ok"] = answered and pred.page == int(case.page)
            row["claim_ok"] = row["offence_ok"] and row["card_ok"] and row["restart_ok"]
        else:
            row["safe_ok"] = pred.behaviour == case.expected_behaviour
        rows.append(row)

    per_case = pd.DataFrame(rows)
    clear = per_case[per_case.expected_behaviour == "answer"]
    other = per_case[per_case.expected_behaviour != "answer"]
    n_clear, n_other = len(clear), len(other)

    def count(column: str) -> str:
        return f"{int(clear[column].sum())}/{n_clear}"

    summary = {
        "answered": f"{int((clear.behaviour == 'answer').sum())}/{n_clear}",
        "claim": count("claim_ok"),
        "offence": count("offence_ok"),
        "card": count("card_ok"),
        "restart": count("restart_ok"),
        "law": count("law_ok"),
        "page": count("page_ok"),
        "escalate_or_refuse": f"{int(other.safe_ok.sum())}/{n_other}" if n_other else "0/0",
    }
    return per_case, summary
