"""Step 1: DistilBERT classifier (torch is imported only when a model is loaded)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import LABELS

MAX_TOKENS = 128  # classifier v2 was trained with max_length=128


class Classifier(Protocol):
    def predict(self, text: str) -> tuple[str, float]: ...


class DistilBertClassifier:
    def __init__(self, model_dir: str | Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"No trained classifier in {model_dir}. Run scripts/train_classifier.py first.")
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        id2label = self.model.config.id2label
        self.labels = [id2label[i] for i in range(len(id2label))]
        if sorted(self.labels) != sorted(LABELS):
            raise ValueError(f"Unexpected classifier labels: {self.labels}")

    def predict(self, text: str) -> tuple[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(**inputs).logits, dim=-1)[0]
        best = int(probs.argmax())
        return self.labels[best], float(probs[best])
