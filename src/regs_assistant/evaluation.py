"""Retrieval evaluation: hit@1, hit@3, MRR at the section level, plus not-found accuracy.

Questions live in data/eval/questions.jsonl. ``expected`` lists acceptable section numbers;
an empty list marks an out-of-scope question that should get "I can't find that".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .retriever import Retriever


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected: tuple[str, ...]
    topic: str = ""


@dataclass
class EvalReport:
    n_in_scope: int
    n_out_of_scope: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    answered_in_scope: float  # share of in-scope questions not refused
    refused_out_of_scope: float  # share of out-of-scope questions correctly refused
    mode: str
    misses: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_questions(path: Path | str) -> list[EvalQuestion]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(EvalQuestion(d["id"], d["question"], tuple(d.get("expected", [])), d.get("topic", "")))
    return out


def rank_of_first_relevant(ranked_sections: list[str], expected: tuple[str, ...]) -> int | None:
    for i, s in enumerate(ranked_sections, 1):
        if s in expected:
            return i
    return None


def evaluate(retriever: Retriever, questions: list[EvalQuestion], k: int = 10) -> EvalReport:
    in_scope = [q for q in questions if q.expected]
    out_scope = [q for q in questions if not q.expected]
    h1 = h3 = rr = answered = 0.0
    misses = []
    for q in in_scope:
        res = retriever.search(q.question, k=k)
        rank = rank_of_first_relevant(res.sections, q.expected)
        h1 += rank == 1
        h3 += rank is not None and rank <= 3
        rr += 1.0 / rank if rank else 0.0
        answered += res.found
        if rank != 1 or not res.found:
            misses.append({"id": q.id, "rank": rank, "found": res.found, "top": res.sections[:3]})
    refused = 0.0
    for q in out_scope:
        res = retriever.search(q.question, k=k)
        refused += not res.found
        if res.found:
            misses.append({"id": q.id, "rank": None, "found": True, "top": res.sections[:3]})
    n = len(in_scope) or 1
    return EvalReport(
        n_in_scope=len(in_scope),
        n_out_of_scope=len(out_scope),
        hit_at_1=round(h1 / n, 4),
        hit_at_3=round(h3 / n, 4),
        mrr=round(rr / n, 4),
        answered_in_scope=round(answered / n, 4),
        refused_out_of_scope=round(refused / (len(out_scope) or 1), 4),
        mode=retriever.mode,
        misses=misses,
    )
