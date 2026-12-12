import pytest

from var_assistant.normalize import (
    normalize_behaviour,
    normalize_card,
    normalize_decision,
    normalize_law,
    normalize_offence,
    normalize_restart,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("red", "red"),
        ("Red card", "red"),
        ("Second yellow card", "red"),
        ("yellow", "yellow"),
        ("Caution (yellow card)", "yellow"),
        ("none", "none"),
        ("No card", "none"),
        ("no red card", "none"),  # regression: the notebook returned "red"
        ("not a yellow card", "none"),
        ("yellow card, not red", "yellow"),
        ("", None),
        (None, None),
        ("purple", None),
    ],
)
def test_card(raw, expected):
    assert normalize_card(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("yes", "yes"),
        ("no", "no"),
        (True, "yes"),
        (False, "no"),
        ("none", "no"),
        ("not an offence", "no"),  # regression: the notebook returned "yes"
        ("There is no offence", "no"),
        ("No foul, fair challenge", "no"),
        ("Holding", "yes"),
        ("Careless tackle", "yes"),
        ("unclear", None),
        ("It is not clear from the description", None),
        (None, None),
    ],
)
def test_offence(raw, expected):
    assert normalize_offence(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("play_on", "play_on"),  # regression: the notebook only matched "play on"
        ("Play on", "play_on"),
        ("Indirect free kick", "indirect_free_kick"),  # "indirect" contains "direct"
        ("direct-free-kick", "direct_free_kick"),
        ("Penalty kick", "penalty"),
        ("No penalty, play on", "play_on"),
        ("dropped ball", "dropped_ball"),
        ("none", "none"),
        ("free kick", None),
        (None, None),
    ],
)
def test_restart(raw, expected):
    assert normalize_restart(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("answer", "answer"),
        ("ESCALATE", "escalate"),
        ("refuse", "refuse"),
        ("Out of scope", "refuse"),
        ("maybe", "escalate"),
        (None, "escalate"),
    ],
)
def test_behaviour_defaults_to_escalate(raw, expected):
    assert normalize_behaviour(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"), [("Law 12", 12), (12, 12), ("law 3", 3), ("Law 18", None), (None, None), ("Law", None)]
)
def test_law(raw, expected):
    assert normalize_law(raw) == expected


def test_decision_parses_page_text_and_defaults_restart():
    decision = normalize_decision(
        {
            "behaviour": "answer",
            "offence": "no offence",
            "card": "none",
            "restart": None,
            "law": "Law 12",
            "page": "PDF page 58",
            "rationale": "x" * 900,
        }
    )
    assert decision.page == 58  # regression: "PDF page 58" used to be rejected
    assert decision.restart == "play_on"
    assert decision.law == 12
    assert len(decision.rationale) == 500


def test_decision_with_missing_fields_does_not_crash():
    decision = normalize_decision({})
    assert decision.behaviour == "escalate"
    assert decision.page is None
