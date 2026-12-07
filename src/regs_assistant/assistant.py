"""Facade that wires corpus -> retriever -> answer (-> optional LLM)."""

from __future__ import annotations

import os
from pathlib import Path

from .answer import Answer, extractive_answer
from .corpus import corpus_dir, load_corpus
from .embeddings import Embedder, embedder_from_name
from .llm import LLMClient, apply_llm
from .models import Corpus
from .retriever import Retriever, Thresholds


class Assistant:
    def __init__(
        self,
        corpus: Corpus,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
        thresholds: Thresholds | None = None,
    ) -> None:
        self.corpus = corpus
        self.retriever = Retriever(corpus.chunks, embedder=embedder, thresholds=thresholds)
        self.llm = llm

    @classmethod
    def from_env(cls, directory: Path | str | None = None, llm: LLMClient | None = None) -> Assistant:
        corpus = load_corpus(directory or corpus_dir())
        embedder = embedder_from_name(os.environ.get("FMCSA_EMBEDDINGS"))
        return cls(corpus, embedder=embedder, llm=llm)

    def ask(self, question: str, use_llm: bool = False, top_k: int = 3) -> Answer:
        question = (question or "").strip()[:500]
        result = self.retriever.search(question, k=max(top_k, 5))
        answer = extractive_answer(question, result, self.corpus.as_of, top_k=top_k)
        if use_llm and self.llm is not None:
            answer = apply_llm(answer, self.llm)
        return answer
