from __future__ import annotations

import pytest

from regs_assistant.assistant import Assistant
from regs_assistant.corpus import load_corpus
from regs_assistant.models import Corpus
from regs_assistant.retriever import Retriever


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    return load_corpus()


@pytest.fixture(scope="session")
def retriever(corpus: Corpus) -> Retriever:
    return Retriever(corpus.chunks)


@pytest.fixture(scope="session")
def assistant(corpus: Corpus) -> Assistant:
    return Assistant(corpus)
