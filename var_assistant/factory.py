"""Build a ready-to-use VarAssistant from the files on disk and the environment."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .llm import CachedLLM, gemini_backend
from .pipeline import VarAssistant

log = logging.getLogger(__name__)

DATA_DIR = Path(os.environ.get("VAR_DATA_DIR", "data"))
CLASSIFIER_DIR = Path(os.environ.get("VAR_CLASSIFIER_DIR", "models/classifier_v2"))
CACHE_DIR = Path(os.environ.get("VAR_CACHE_DIR", ".cache/llm"))


def build_assistant(
    use_classifier: bool = True,
    cache_dir: str | Path = CACHE_DIR,
    classifier_dir: str | Path = CLASSIFIER_DIR,
) -> VarAssistant:
    try:
        from dotenv import load_dotenv

        load_dotenv()  # GEMINI_API_KEY from .env
    except ImportError:
        pass

    classifier = None
    if use_classifier:
        from .classifier import DistilBertClassifier

        classifier = DistilBertClassifier(classifier_dir)
    llm = CachedLLM(gemini_backend(), cache_dir)
    return VarAssistant.from_pages_file(DATA_DIR / "laws_pages.json", llm, classifier)
