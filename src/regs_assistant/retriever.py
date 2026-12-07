"""Hybrid retrieval: BM25 (always) + optional dense embeddings fused with reciprocal rank fusion.

The "not found" decision lives here too, because it depends on retrieval evidence:
the top passage must score above ``min_score`` AND contain enough of the asker's own
content words (``min_coverage``). Words that a synonym rule rewrote count as covered when
any of the rule's regulation words appear in the passage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .bm25 import BM25
from .embeddings import Embedder, cosine
from .models import Chunk
from .synonyms import NormalizedQuery, normalize_query
from .text import tokenize

# Question words that carry no regulatory meaning; excluded from the coverage check.
QUESTION_NOISE = frozenset(
    tokenize(
        "many much long allowed allow legal rule rules regulation regulations required require requirement "
        "need needs okay ok happen happens mean means say says tell know question fmcsa dot federal cfr "
        "count counts still keep take taking really ever exactly anything something someone somebody "
        "else well like want",
        keep_stopwords=True,
    )
)
EXPANSION_WEIGHT = 0.5
RRF_K = 60


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # fused score used for ranking
    bm25: float
    coverage: float
    matched_terms: frozenset[str]
    dense: float | None = None


@dataclass
class RetrievalResult:
    query: NormalizedQuery
    hits: list[Hit]
    found: bool
    reason: str = ""
    query_terms: dict[str, float] = field(default_factory=dict)

    @property
    def sections(self) -> list[str]:
        """Distinct section numbers in rank order."""
        seen: list[str] = []
        for h in self.hits:
            if h.chunk.section not in seen:
                seen.append(h.chunk.section)
        return seen


@dataclass(frozen=True)
class Thresholds:
    min_score: float = 4.0
    min_coverage: float = 0.5


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        thresholds: Thresholds | None = None,
        synonyms: dict[tuple[str, ...], str] | None = None,
    ) -> None:
        self.chunks = chunks
        self.synonyms = synonyms  # None = built-in trucker vocabulary; {} disables expansion
        self.thresholds = thresholds or Thresholds()
        self.doc_tokens = [tokenize(c.search_text) for c in chunks]
        self.doc_sets = [set(t) for t in self.doc_tokens]
        self.bm25 = BM25(self.doc_tokens)
        self.embedder = embedder
        self.doc_vecs = embedder.embed([c.search_text for c in chunks]) if embedder else None

    @property
    def mode(self) -> str:
        return f"hybrid(bm25+{self.embedder.name})" if self.embedder else "bm25"

    def query_terms(self, nq: NormalizedQuery) -> dict[str, float]:
        terms: dict[str, float] = {}
        for t in tokenize(nq.text):
            terms[t] = 1.0
        for exp in nq.expansions:
            for t in tokenize(exp):
                terms.setdefault(t, EXPANSION_WEIGHT)
        return terms

    def _coverage(self, nq: NormalizedQuery, doc: set[str]) -> tuple[float, frozenset[str]]:
        original = [t for t in dict.fromkeys(tokenize(nq.text)) if t not in QUESTION_NOISE]
        rule_hits: dict[str, bool] = {}
        for phrases, exp in zip(nq.matched, nq.expansions, strict=True):
            hit = any(t in doc for t in tokenize(exp))
            for phrase in phrases:
                for t in tokenize(phrase, keep_stopwords=True):
                    rule_hits[t] = rule_hits.get(t, False) or hit
        matched = {t for t in original if t in doc or rule_hits.get(t)}
        if not original:
            return 0.0, frozenset()
        return len(matched) / len(original), frozenset(matched)

    def search(self, query: str, k: int = 5) -> RetrievalResult:
        nq = normalize_query(query, self.synonyms)
        terms = self.query_terms(nq)
        if not terms or not self.chunks:
            return RetrievalResult(nq, [], False, "The question has no searchable words.", terms)
        bm = self.bm25.scores(terms)
        order_bm = sorted(range(len(bm)), key=lambda i: bm[i], reverse=True)
        dense: list[float] | None = None
        if self.embedder and self.doc_vecs is not None:
            qv = self.embedder.embed([nq.expanded_text])[0]
            dense = [cosine(qv, dv) for dv in self.doc_vecs]
            order_dense = sorted(range(len(dense)), key=lambda i: dense[i], reverse=True)
            fused = [0.0] * len(bm)
            for rank, i in enumerate(order_bm):
                fused[i] += 1.0 / (RRF_K + rank + 1)
            for rank, i in enumerate(order_dense):
                fused[i] += 1.0 / (RRF_K + rank + 1)
            order = sorted(range(len(bm)), key=lambda i: fused[i], reverse=True)
            final = fused
        else:
            order, final = order_bm, bm
        hits = []
        for i in order[:k]:
            cov, matched = self._coverage(nq, self.doc_sets[i])
            hits.append(
                Hit(self.chunks[i], final[i], bm[i], cov, matched, dense[i] if dense is not None else None)
            )
        found, reason = self._decide(hits)
        return RetrievalResult(nq, hits, found, reason, terms)

    def _decide(self, hits: list[Hit]) -> tuple[bool, str]:
        if not hits:
            return False, "No passages matched."
        top = max(hits[:3], key=lambda h: (h.coverage, h.bm25))
        if top.bm25 < self.thresholds.min_score:
            return (
                False,
                f"Best match scored {top.bm25:.2f}, below the {self.thresholds.min_score} threshold.",
            )
        if top.coverage < self.thresholds.min_coverage:
            return False, (
                f"Best match covers {top.coverage:.0%} of the question's key words "
                f"(needs {self.thresholds.min_coverage:.0%})."
            )
        return True, ""
