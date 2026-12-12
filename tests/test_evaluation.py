import pandas as pd
import pytest

from var_assistant.evaluation import FrozenSetModifiedError, check_eval_set, load_eval_set, score, sha256_file
from var_assistant.schema import Decision

ROWS = [
    {
        "id": 1,
        "incident": "a",
        "category": "foul",
        "offence": "yes",
        "card": "red",
        "restart": "direct_free_kick",
        "law": "Law 12",
        "page": 63,
        "expected_behaviour": "answer",
    },
    {
        "id": 2,
        "incident": "b",
        "category": "offside",
        "offence": "yes",
        "card": "none",
        "restart": "indirect_free_kick",
        "law": "Law 11",
        "page": 55,
        "expected_behaviour": "answer",
    },
    {
        "id": 3,
        "incident": "c",
        "category": None,
        "offence": None,
        "card": None,
        "restart": None,
        "law": None,
        "page": None,
        "expected_behaviour": "refuse",
    },
]


@pytest.fixture
def eval_csv(tmp_path):
    path = tmp_path / "eval_set_frozen.csv"
    pd.DataFrame(ROWS).to_csv(path, index=False)
    (tmp_path / "eval_set_frozen.csv.sha256").write_text(sha256_file(path) + "  eval_set_frozen.csv\n")
    return path


def test_frozen_set_loads(eval_csv):
    assert len(load_eval_set(eval_csv)) == 3


def test_modified_set_is_refused(eval_csv):
    eval_csv.write_text(eval_csv.read_text().replace("Law 12", "Law 13"))
    with pytest.raises(FrozenSetModifiedError):
        load_eval_set(eval_csv)


def test_set_without_hash_is_refused(eval_csv):
    eval_csv.with_name("eval_set_frozen.csv.sha256").unlink()
    with pytest.raises(FrozenSetModifiedError):
        load_eval_set(eval_csv)


def test_check_finds_bad_values():
    bad = pd.DataFrame([{**ROWS[0], "card": "orange"}])
    assert any("bad card" in p for p in check_eval_set(bad))


def test_strict_scoring():
    df = pd.DataFrame(ROWS)
    predictions = {
        1: Decision("answer", "yes", "red", "direct_free_kick", 12, 63),
        # right fields but escalated: does NOT count (bug fixed during the project)
        2: Decision("escalate", "yes", "none", "indirect_free_kick", 11, 55),
        3: Decision("refuse"),
    }
    per_case, summary = score(predictions, df)
    assert summary == {
        "answered": "1/2",
        "claim": "1/2",
        "offence": "1/2",
        "card": "1/2",
        "restart": "1/2",
        "law": "1/2",
        "page": "1/2",
        "escalate_or_refuse": "1/1",
    }


def test_missing_prediction_counts_as_wrong():
    _, summary = score({}, pd.DataFrame(ROWS))
    assert summary["claim"] == "0/2"
    assert summary["escalate_or_refuse"] == "0/1"
