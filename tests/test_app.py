"""Smoke tests of the web app with a fake assistant (skipped if Gradio is not installed)."""

import importlib
import sys

import pytest

from tests.conftest import FakeBackend, FakeClassifier
from var_assistant.pipeline import VarAssistant

gr = pytest.importorskip("gradio")


@pytest.fixture
def app(monkeypatch, make_llm, pages):
    backend = FakeBackend(
        decision={
            "behaviour": "answer",
            "offence": "yes",
            "card": "red",
            "restart": "direct_free_kick",
            "law": 12,
            "page": 63,
            "rationale": "<img src=x onerror=alert(1)> **bold**",
        }
    )
    assistant = VarAssistant(make_llm(backend), pages, classifier=FakeClassifier())
    monkeypatch.setattr("var_assistant.factory.build_assistant", lambda **kwargs: assistant)
    sys.modules.pop("app", None)
    return importlib.import_module("app")


def test_decision_is_rendered_and_rationale_kept_out_of_markdown(app):
    markdown, rationale = app.rule("A defender pulls the striker's shirt and denies a clear goal chance.")
    assert "Law 12, PDF page 63" in markdown
    assert "red" in markdown
    assert "<img" not in markdown  # generated text never reaches the Markdown component
    assert rationale.startswith("<img")  # shown as plain text in a Textbox instead


def test_invalid_input_gives_a_friendly_error(app):
    with pytest.raises(gr.Error, match="at least one full sentence"):
        app.rule("foul")


def test_gradio_analytics_are_disabled(app):
    assert app.os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"


def test_unexpected_errors_do_not_leak_details(app, monkeypatch):
    def boom(_):
        raise RuntimeError("secret internal path /home/user/key")

    monkeypatch.setattr(app.ASSISTANT, "run", boom)
    with pytest.raises(gr.Error) as info:
        app.rule("A defender pulls the striker's shirt and denies a clear goal chance.")
    assert "secret" not in str(info.value)
