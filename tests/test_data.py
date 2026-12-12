"""Checks on the real datasets shipped in data/."""

import difflib
from pathlib import Path

import pandas as pd
import pytest

from var_assistant.config import LABELS
from var_assistant.evaluation import load_eval_set

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def eval_set():
    return load_eval_set(DATA / "eval_set_frozen.csv")  # also checks the frozen SHA-256


@pytest.fixture(scope="module")
def train_set():
    return pd.read_csv(DATA / "train_set_v2.csv")


def test_eval_set_composition(eval_set):
    assert eval_set.expected_behaviour.value_counts().to_dict() == {"answer": 24, "escalate": 3, "refuse": 3}
    clear = eval_set[eval_set.expected_behaviour == "answer"]
    assert clear.category.value_counts().to_dict() == dict.fromkeys(LABELS, 4)


def test_eval_pages_are_in_laws_11_and_12(eval_set):
    clear = eval_set[eval_set.expected_behaviour == "answer"]
    for row in clear.itertuples():
        expected_law = "Law 11" if int(row.page) in (55, 56, 57) else "Law 12"
        assert row.law == expected_law, f"case {row.id}"


def test_train_set_is_balanced_and_clean(train_set):
    assert len(train_set) == 210
    assert train_set.category.value_counts().to_dict() == dict.fromkeys(LABELS, 35)
    assert train_set.id.is_unique
    assert not train_set.incident.str.lower().duplicated().any()


def test_no_training_incident_is_a_near_copy_of_a_test_incident(train_set, eval_set):
    for train_text in train_set.incident:
        for test_text in eval_set.incident:
            ratio = difflib.SequenceMatcher(None, train_text.lower(), test_text.lower()).ratio()
            assert ratio <= 0.6, f"possible leak: {train_text[:60]!r}"
