import json

import pytest

from var_assistant.llm import MissingAPIKeyError, TemporaryLLMError, gemini_backend, parse_json_object


def test_second_identical_call_uses_the_cache(make_llm, fake_backend):
    llm = make_llm(fake_backend)
    first = llm.generate("prompt", system="decide")
    second = llm.generate("prompt", system="decide")
    assert len(fake_backend.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text
    assert llm.stats == {"api_calls": 1, "cache_hits": 1}


def test_cache_does_not_store_the_prompt(make_llm, fake_backend, tmp_path):
    make_llm(fake_backend).generate("PRIVATE user text", system="decide")
    stored = [p.read_text() for p in (tmp_path / "cache").glob("*.json")]
    assert len(stored) == 1
    assert "PRIVATE" not in stored[0]


def test_fallback_model_is_recorded(make_llm):
    attempts = []

    def flaky(prompt, system, model, temperature, json_output):
        attempts.append(model)
        if len(attempts) < 3:
            raise TemporaryLLMError("503")
        return "ok"

    response = make_llm(flaky).generate("p")
    assert attempts == ["main-model", "main-model", "fallback-model"]
    assert response.model == "fallback-model"  # the notebook reported this as the main model


def test_gives_up_after_max_retries(make_llm):
    def always_busy(*args):
        raise TemporaryLLMError("503")

    with pytest.raises(TemporaryLLMError):
        make_llm(always_busy, max_retries=3).generate("p")


def test_permanent_errors_are_not_retried(make_llm):
    calls = []

    def broken(*args):
        calls.append(1)
        raise PermissionError("invalid key")

    with pytest.raises(PermissionError):
        make_llm(broken).generate("p")
    assert len(calls) == 1


def test_corrupted_cache_file_is_ignored(make_llm, fake_backend, tmp_path):
    llm = make_llm(fake_backend)
    llm.generate("p")
    for path in (tmp_path / "cache").glob("*.json"):
        path.write_text("{ half written")
    assert llm.generate("p").cached is False
    assert len(fake_backend.calls) == 2


def test_rate_limit_waits_when_the_minute_is_full(make_llm, fake_backend):
    waits = []
    llm = make_llm(fake_backend, max_calls_per_minute=2, sleep=waits.append, clock=lambda: 100.0)
    for i in range(3):
        llm.generate(f"p{i}")
    assert len(waits) == 1


def test_missing_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        gemini_backend()


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here it is: {"a": 1}'])
def test_parse_json_object_tolerates_wrappers(text):
    assert parse_json_object(text) == {"a": 1}


@pytest.mark.parametrize("text", ["[1, 2]", "no json here", ""])
def test_parse_json_object_rejects_non_objects(text):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_json_object(text)
