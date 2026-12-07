"""Optional LLM mode with a grounding prompt and a citation post-check.

The model only sees the retrieved passages. Every § it cites must belong to a passage we
retrieved; otherwise the LLM text is withheld and the extractive answer is shown instead.
API keys come from the environment and are never stored.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .answer import NOT_FOUND_MESSAGE, Answer
from .models import Chunk

CITATION_RE = re.compile(r"§+\s*(\d{3}\.\d+)((?:\([A-Za-z0-9]{1,5}\))*)")

SYSTEM_PROMPT = f"""You answer questions about the U.S. Federal Motor Carrier Safety Regulations.
Rules:
1. Use ONLY the numbered regulation passages provided. Do not use outside knowledge.
2. After every statement, cite the passage it came from, using its citation exactly as given,
   e.g. [§ 395.3(a)(2)].
3. Quote short phrases from the passages where precision matters (hours, distances, numbers).
4. If the passages do not answer the question, reply exactly: {NOT_FOUND_MESSAGE}
5. Do not give legal advice and do not guess. Keep the answer under 150 words."""


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        ctx = f"(Context: {c.context})\n" if c.context else ""
        blocks.append(f"[{i}] {c.citation} — {c.section_heading}\n{ctx}{c.text}")
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


@dataclass(frozen=True)
class CitationCheck:
    ok: bool
    cited: tuple[str, ...]
    unsupported: tuple[str, ...]
    refused: bool = False


def _compatible(cited_section: str, cited_label: str, chunk: Chunk) -> bool:
    if cited_section != chunk.section:
        return False
    if not cited_label or not chunk.label:
        return True  # section-level citation, or a chunk without a paragraph label
    # § 395.3(a)(3)(ii) is supported by chunk (a)(3) and vice versa.
    return cited_label.startswith(chunk.label) or chunk.label.startswith(cited_label)


def check_citations(text: str, chunks: list[Chunk]) -> CitationCheck:
    if text.strip().startswith(NOT_FOUND_MESSAGE.rstrip(".")):
        return CitationCheck(ok=True, cited=(), unsupported=(), refused=True)
    cited = [(m.group(1), m.group(2)) for m in CITATION_RE.finditer(text)]
    unsupported = [f"§ {s}{label}" for s, label in cited if not any(_compatible(s, label, c) for c in chunks)]
    labels = tuple(dict.fromkeys(f"§ {s}{label}" for s, label in cited))
    ok = bool(cited) and not unsupported
    return CitationCheck(ok=ok, cited=labels, unsupported=tuple(dict.fromkeys(unsupported)))


def apply_llm(answer: Answer, client: LLMClient) -> Answer:
    """Ask the LLM to rewrite the extractive answer; keep its text only if citations check out."""
    if not answer.found:
        return answer
    chunks = [p.chunk for p in answer.passages]
    answer.mode = f"llm:{client.name}"
    try:
        text = client.complete(SYSTEM_PROMPT, build_user_prompt(answer.question, chunks))
    except Exception as exc:  # noqa: BLE001 - network/API errors must not break the answer
        answer.warnings.append(f"LLM call failed ({type(exc).__name__}); showing extractive answer.")
        answer.mode = "extractive"
        return answer
    check = check_citations(text, chunks)
    if check.refused:
        answer.llm_text = NOT_FOUND_MESSAGE
        answer.warnings.append("The LLM said the passages do not answer the question; review them yourself.")
    elif not check.ok:
        reason = (
            f"cited {', '.join(check.unsupported)}, which was not retrieved"
            if check.unsupported
            else "gave no § citations"
        )
        answer.warnings.append(f"LLM answer withheld: it {reason}. Showing the extractive answer.")
    else:
        answer.llm_text = text.strip()
    return answer


class AnthropicClient:  # pragma: no cover - network
    def __init__(self, api_key: str, model: str) -> None:
        self.name = f"anthropic/{model}"
        self._key, self._model = api_key, model

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self._model,
            "max_tokens": 600,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode(),
            headers={
                "x-api-key": self._key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
        return "".join(b.get("text", "") for b in data.get("content", []))


class OpenAIClient:  # pragma: no cover - network
    def __init__(self, api_key: str, model: str) -> None:
        self.name = f"openai/{model}"
        self._key, self._model = api_key, model

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self._model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"]


def client_from_env(env: dict[str, str] | None = None) -> LLMClient | None:
    """Return a client if a key is set in the environment, else None (offline mode)."""
    e = os.environ if env is None else env
    if e.get("ANTHROPIC_API_KEY"):
        return AnthropicClient(e["ANTHROPIC_API_KEY"], e.get("FMCSA_ANTHROPIC_MODEL", "claude-sonnet-4-5"))
    if e.get("OPENAI_API_KEY"):
        return OpenAIClient(e["OPENAI_API_KEY"], e.get("FMCSA_OPENAI_MODEL", "gpt-4o-mini"))
    return None
