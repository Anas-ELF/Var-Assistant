"""Shared fixtures: a tiny fake rulebook and a fake Gemini, so tests run offline and without a key."""

import json

import pytest

from var_assistant.corpus import Page
from var_assistant.llm import CachedLLM

FILLER = "The referee applies this rule during the match according to the Laws. " * 3


@pytest.fixture
def pages():
    return [
        Page(10, "Laws of the Game 2026/27 | Notes. Law 5 | The Referee mentioned in the notes. " + FILLER),
        Page(23, "Law 1 | The Field of Play\nThe field of play must be rectangular. " + FILLER),
        Page(55, "Law 11 | Offside\nA player is in an offside position if any part of the head is nearer. " + FILLER),
        Page(56, "A player in an offside position is penalised when interfering with play. " + FILLER),
        Page(
            60,
            "Law 12 | Fouls and Misconduct\nA goalkeeper handling the ball after it is deliberately kicked "
            "by a team-mate gives an indirect free kick. " + FILLER,
        ),
        Page(
            63,
            "Law 12 | Fouls and Misconduct\nDenying an obvious goal-scoring opportunity is a sending-off "
            "offence and a direct free kick or penalty. " + FILLER,
        ),
        Page(80, "Law 18 | Something outside the corpus. " + FILLER),
    ]


class FakeBackend:
    """Stands in for Gemini: returns canned JSON for the facts and decide steps."""

    def __init__(self, facts=None, decision=None):
        self.facts = facts or {"in_scope": True, "facts": "foul", "uncertainty": "low", "needs_human_review": False}
        self.decision = decision or {
            "behaviour": "answer",
            "offence": "yes",
            "card": "red",
            "restart": "direct_free_kick",
            "law": "Law 12",
            "page": 63,
            "rationale": "DOGSO outside the area.",
        }
        self.calls = []

    def __call__(self, prompt, system, model, temperature, json_output):
        self.calls.append({"prompt": prompt, "system": system, "model": model})
        if "extract facts" in (system or ""):
            return json.dumps(self.facts)
        return json.dumps(self.decision)


@pytest.fixture
def fake_backend():
    return FakeBackend()


@pytest.fixture
def make_llm(tmp_path):
    def _make(backend, **kwargs):
        kwargs.setdefault("sleep", lambda seconds: None)
        return CachedLLM(backend, tmp_path / "cache", model="main-model", fallback_model="fallback-model", **kwargs)

    return _make


class FakeClassifier:
    def __init__(self, label="foul", confidence=0.9):
        self.result = (label, confidence)

    def predict(self, text):
        return self.result
