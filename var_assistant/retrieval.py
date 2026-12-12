"""Step 2: TF-IDF retrieval (found the right page more often than embeddings: 12/24 vs 9/24)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("The corpus is empty: build it with scripts/build_corpus.py first")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform(chunk.text for chunk in chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        best = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[int(i)], float(scores[i])) for i in best]
