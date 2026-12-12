from dataclasses import replace

import pytest

from var_assistant.schema import Decision
from var_assistant.verify import verify

LAW_BY_PAGE = {58: 12, 60: 12, 63: 12, 55: 11}
GOOD = Decision("answer", "yes", "red", "direct_free_kick", 12, 63, "DOGSO")
CLEAR_FACTS = {"in_scope": True, "uncertainty": "low", "needs_human_review": False}


def test_valid_answer_is_kept():
    assert verify(GOOD, CLEAR_FACTS, LAW_BY_PAGE, 0.9).reason == "verified"


@pytest.mark.parametrize(
    ("change", "facts", "confidence", "behaviour", "reason"),
    [
        ({}, {"in_scope": False}, 0.9, "refuse", "out_of_scope"),
        ({}, {"in_scope": "false"}, 0.9, "refuse", "out_of_scope"),
        ({"behaviour": "refuse"}, CLEAR_FACTS, 0.9, "refuse", "model_refused"),
        ({}, {"in_scope": True, "uncertainty": "high"}, 0.9, "escalate", "uncertain_facts"),
        ({}, {"in_scope": True, "needs_human_review": "true"}, 0.9, "escalate", "uncertain_facts"),
        ({"behaviour": "escalate"}, CLEAR_FACTS, 0.9, "escalate", "model_escalated"),
        ({}, CLEAR_FACTS, 0.29, "escalate", "low_classifier_confidence"),
        ({"card": None}, CLEAR_FACTS, 0.9, "escalate", "invalid_decision_fields"),
        ({"offence": "no", "card": "red"}, CLEAR_FACTS, 0.9, "escalate", "inconsistent_decision"),
        ({"page": None}, CLEAR_FACTS, 0.9, "escalate", "page_outside_laws_1_17"),
        ({"page": 120}, CLEAR_FACTS, 0.9, "escalate", "page_outside_laws_1_17"),
        ({"law": 11}, CLEAR_FACTS, 0.9, "escalate", "law_does_not_match_page"),
    ],
)
def test_rules_override_the_model(change, facts, confidence, behaviour, reason):
    result = verify(replace(GOOD, **change), facts, LAW_BY_PAGE, confidence)
    assert (result.behaviour, result.reason) == (behaviour, reason)


def test_classifier_rule_is_skipped_without_classifier():
    assert verify(GOOD, CLEAR_FACTS, LAW_BY_PAGE, None).behaviour == "answer"
