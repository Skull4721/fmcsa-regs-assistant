"""Extractive answering: cited passages, highlighted terms, and a template summary.

Nothing here writes new regulatory language. The summary quotes one sentence from the
retrieved text and names the sections it came from.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from .models import Chunk
from .retriever import Hit, RetrievalResult
from .text import stem, tokenize

NOT_FOUND_MESSAGE = "I can't find that in the regulations."
DISCLAIMER = (
    "Not legal advice. Regulations change: check the current text on eCFR and FMCSA guidance "
    "before acting. FMCSA interpretations and guidance are not included in this tool."
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.;:])\s+(?=[(A-Z“\"])|\n")


@dataclass(frozen=True)
class Passage:
    chunk: Chunk
    score: float
    highlighted_html: str
    context: str = ""

    @property
    def citation(self) -> str:
        return self.chunk.citation


@dataclass
class Answer:
    question: str
    found: bool
    passages: list[Passage]
    summary: str
    as_of: str
    mode: str = "extractive"
    reason: str = ""
    warnings: list[str] = field(default_factory=list)
    llm_text: str | None = None
    expansions: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "found": self.found,
            "mode": self.mode,
            "summary": self.summary,
            "llm_answer": self.llm_text,
            "reason": self.reason,
            "warnings": self.warnings,
            "as_of": self.as_of,
            "query_expansions": list(self.expansions),
            "passages": [
                {
                    "citation": p.citation,
                    "section_heading": p.chunk.section_heading,
                    "text": p.chunk.text,
                    "context": p.context,
                    "url": p.chunk.url,
                    "score": round(p.score, 4),
                }
                for p in self.passages
            ],
            "disclaimer": DISCLAIMER,
        }


def query_stems(result: RetrievalResult) -> set[str]:
    return {t for t, w in result.query_terms.items() if w >= 1.0} | {
        t for t, w in result.query_terms.items() if w < 1.0 and len(t) > 2
    }


def highlight(text: str, stems: set[str]) -> str:
    """HTML-escape ``text`` and wrap words whose stem is in ``stems`` with <mark>."""
    out: list[str] = []
    pos = 0
    for m in _WORD_RE.finditer(text):
        out.append(html.escape(text[pos : m.start()]))
        word = m.group(0)
        if stem(word.lower()) in stems:
            out.append(f"<mark>{html.escape(word)}</mark>")
        else:
            out.append(html.escape(word))
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


def best_sentence(text: str, stems: set[str]) -> str:
    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s and s.strip()]
    if not sentences:
        return text.strip()
    scored = [(len(set(tokenize(s)) & stems), -i, s) for i, s in enumerate(sentences)]
    return max(scored)[2]


def build_summary(hits: list[Hit], stems: set[str]) -> str:
    top = hits[0].chunk
    quote = best_sentence(top.text, stems)
    if len(quote) > 400:
        quote = quote[:397].rsplit(" ", 1)[0] + " …"
    others = []
    for h in hits[1:]:
        if h.chunk.citation != top.citation and h.chunk.citation not in others:
            others.append(h.chunk.citation)
    summary = f"Closest match: {top.citation} ({top.section_heading.rstrip('.')}). It reads: “{quote}”"
    if others:
        summary += f" Related: {', '.join(others[:3])}."
    return summary


def extractive_answer(question: str, result: RetrievalResult, as_of: str, top_k: int = 3) -> Answer:
    if not result.found:
        return Answer(
            question=question,
            found=False,
            passages=[],
            summary=NOT_FOUND_MESSAGE,
            as_of=as_of,
            reason=result.reason,
            expansions=result.query.expansions,
        )
    stems = query_stems(result)
    hits = result.hits[:top_k]
    passages = [Passage(h.chunk, h.score, highlight(h.chunk.text, stems), h.chunk.context) for h in hits]
    return Answer(
        question=question,
        found=True,
        passages=passages,
        summary=build_summary(hits, stems),
        as_of=as_of,
        expansions=result.query.expansions,
    )
