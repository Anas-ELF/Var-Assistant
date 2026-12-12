"""Gemini calls with a disk cache, a rate limit, retries and a fallback model."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import FALLBACK_MODEL, MODEL

log = logging.getLogger(__name__)

# (prompt, system, model, temperature, json_output) -> text
Backend = Callable[[str, "str | None", str, float, bool], str]

TEMPORARY_HTTP_CODES = {429, 500, 503}


class TemporaryLLMError(Exception):
    """The model is overloaded or rate-limited: retrying later can succeed."""


class MissingAPIKeyError(RuntimeError):
    """GEMINI_API_KEY is not set."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str  # model that answered (can be the fallback)
    cached: bool


def gemini_backend(api_key: str | None = None) -> Backend:
    """Backend that calls Gemini. The key comes from the argument or GEMINI_API_KEY."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise MissingAPIKeyError("GEMINI_API_KEY is not set. Copy .env.example to .env or export the variable.")

    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=key)

    def call(prompt: str, system: str | None, model: str, temperature: float, json_output: bool) -> str:
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system,
            response_mime_type="application/json" if json_output else None,
        )
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
        except errors.APIError as exc:
            if exc.code in TEMPORARY_HTTP_CODES:
                raise TemporaryLLMError(f"Gemini returned HTTP {exc.code}") from exc
            raise
        return response.text or ""

    return call


class CachedLLM:
    """Cache keyed on the request; stores the answer and the model that gave it, not the prompt."""

    def __init__(
        self,
        backend: Backend,
        cache_dir: str | Path,
        model: str = MODEL,
        fallback_model: str | None = FALLBACK_MODEL,
        max_calls_per_minute: int = 12,
        max_retries: int = 5,
        backoff_seconds: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.fallback_model = fallback_model
        self.max_calls_per_minute = max_calls_per_minute
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._clock = clock
        self._recent_calls: deque[float] = deque()
        self.stats = {"api_calls": 0, "cache_hits": 0}

    def _cache_path(self, prompt: str, system: str | None, temperature: float, json_output: bool) -> Path:
        key_source = json.dumps([self.model, system, prompt, temperature, json_output], ensure_ascii=False)
        return self.cache_dir / f"{hashlib.sha256(key_source.encode()).hexdigest()}.json"

    def _read_cache(self, path: Path) -> LLMResponse | None:
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(text=record["text"], model=record["model"], cached=True)
        except (json.JSONDecodeError, KeyError, OSError):
            log.warning("Ignoring unreadable cache file %s", path.name)
            return None

    def _write_cache(self, path: Path, response: LLMResponse) -> None:
        # write then rename, so a crash never leaves half a file
        record = {"model": response.model, "text": response.text}
        fd, tmp = tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _wait_for_rate_limit(self) -> None:
        now = self._clock()
        while self._recent_calls and now - self._recent_calls[0] > 60:
            self._recent_calls.popleft()
        if len(self._recent_calls) >= self.max_calls_per_minute:
            wait = 60 - (now - self._recent_calls[0]) + 1
            log.info("Rate limit reached, waiting %.0fs", wait)
            self._sleep(wait)
        self._recent_calls.append(self._clock())

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        json_output: bool = False,
    ) -> LLMResponse:
        path = self._cache_path(prompt, system, temperature, json_output)
        cached = self._read_cache(path)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return cached

        model = self.model
        for attempt in range(self.max_retries):
            self._wait_for_rate_limit()
            try:
                text = self.backend(prompt, system, model, temperature, json_output)
                break
            except TemporaryLLMError:
                if attempt == self.max_retries - 1:
                    raise
                if attempt >= 1 and self.fallback_model and model != self.fallback_model:
                    log.warning("%s keeps failing, switching to %s", model, self.fallback_model)
                    model = self.fallback_model
                wait = self.backoff_seconds * (attempt + 1)
                log.warning(
                    "Temporary LLM error (attempt %d/%d), retrying in %.0fs", attempt + 1, self.max_retries, wait
                )
                self._sleep(wait)

        self.stats["api_calls"] += 1
        response = LLMResponse(text=text, model=model, cached=False)
        self._write_cache(path, response)
        return response


def parse_json_object(text: str) -> dict:
    """Parse the JSON object in a model answer, even if it is wrapped in text or a code fence."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("The model did not return a JSON object") from None
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("The model returned JSON that is not an object")
    return value
