"""Okapi BM25 over pre-tokenized documents, with weighted query terms. No dependencies."""

from __future__ import annotations

import math
from collections import Counter


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = (sum(self.len) / self.n) if self.n else 0.0
        df: Counter[str] = Counter()
        for d in self.tf:
            df.update(d.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: dict[str, float], i: int) -> float:
        tf = self.tf[i]
        norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl) if self.avgdl else self.k1
        total = 0.0
        for term, weight in query.items():
            f = tf.get(term)
            if not f:
                continue
            total += weight * self.idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + norm)
        return total

    def scores(self, query: dict[str, float]) -> list[float]:
        return [self.score(query, i) for i in range(self.n)]

    def max_term_score(self, term: str) -> float:
        """Upper bound of one term's contribution (tf -> infinity), used for coverage maths."""
        return self.idf.get(term, 0.0) * (self.k1 + 1)
