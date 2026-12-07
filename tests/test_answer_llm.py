from __future__ import annotations

from dataclasses import dataclass, field

from regs_assistant.answer import NOT_FOUND_MESSAGE, best_sentence, highlight
from regs_assistant.assistant import Assistant
from regs_assistant.llm import (
    SYSTEM_PROMPT,
    build_user_prompt,
    check_citations,
    client_from_env,
)
from regs_assistant.models import Chunk


@dataclass
class FakeLLM:
    reply: str
    name: str = "fake"
    calls: list = field(default_factory=list)

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


class BrokenLLM:
    name = "broken"

    def complete(self, system: str, user: str) -> str:
        raise TimeoutError("network down")


CHUNKS = [
    Chunk("395.3", "395", "Maximum driving time.", "(a)(3)", "(3) Driving time ... 11 hours"),
    Chunk("395.1", "395", "Scope.", "(g)(1)(ii)", "(ii) Sleeper berth ..."),
    Chunk("395.2", "395", "Definitions.", "", "Driving time means ..."),
]


# --- highlighting and summary -----------------------------------------------------------
def test_highlight_marks_stems_and_escapes_html():
    out = highlight("Drivers <b> driving & hours", {"driv", "hour"})
    assert "<mark>driving</mark>" in out and "<mark>hours</mark>" in out
    assert "&lt;b&gt;" in out and "&amp;" in out
    assert "<mark>Drivers</mark>" not in out  # stem("drivers") == "driver"


def test_best_sentence_picks_most_overlap():
    text = "A driver may not drive. A total of 11 hours driving time is allowed."
    assert best_sentence(text, {"11", "hour"}).startswith("A total of 11 hours")


def test_extractive_answer_cites_and_quotes_retrieved_text(assistant):
    ans = assistant.ask("How does the 34 hour restart work?")
    assert ans.found and ans.mode == "extractive"
    assert ans.passages[0].citation.startswith("§ 395.3")
    quote = ans.summary.split("“", 1)[1].rsplit("”", 1)[0].rstrip(" …")
    assert quote in ans.passages[0].chunk.text  # summary text is copied, not generated
    d = ans.to_dict()
    assert d["as_of"] == "2026-12-03" and d["passages"][0]["url"].startswith("https://www.ecfr.gov/")


def test_not_found_answer(assistant):
    ans = assistant.ask("What is the best truck stop in Wyoming?")
    assert not ans.found and ans.summary == NOT_FOUND_MESSAGE and ans.passages == []


# --- citation post-check ----------------------------------------------------------------
def test_check_accepts_retrieved_citations_and_subparagraphs():
    text = "Up to 11 hours [§ 395.3(a)(3)(i)]. Split rest is allowed [§ 395.1(g)(1)(ii)]. See § 395.2."
    check = check_citations(text, CHUNKS)
    assert check.ok and check.unsupported == ()
    assert "§ 395.3(a)(3)(i)" in check.cited


def test_check_rejects_unretrieved_section_and_paragraph():
    assert check_citations("Per § 392.80 texting is banned.", CHUNKS).unsupported == ("§ 392.80",)
    assert not check_citations("Per § 395.3(b)(1) ...", CHUNKS).ok


def test_check_rejects_answer_without_citations():
    check = check_citations("You can drive 11 hours.", CHUNKS)
    assert not check.ok and check.cited == ()


def test_check_detects_refusal():
    assert check_citations(NOT_FOUND_MESSAGE, CHUNKS).refused


def test_prompt_contains_only_retrieved_passages():
    user = build_user_prompt("q?", CHUNKS[:1])
    assert "§ 395.3(a)(3)" in user and "395.1" not in user
    assert NOT_FOUND_MESSAGE in SYSTEM_PROMPT


def test_llm_answer_kept_when_grounded(corpus):
    fake = FakeLLM("A 7- or 8-day period may end with 34 consecutive hours off duty [§ 395.3(c)(1)].")
    ans = Assistant(corpus, llm=fake).ask("How does the 34 hour restart work?", use_llm=True)
    assert ans.llm_text and ans.mode == "llm:fake" and not ans.warnings
    assert "§ 395.3" in fake.calls[0][1]


def test_llm_answer_withheld_when_citing_unretrieved_section(corpus):
    fake = FakeLLM("You may restart after 34 hours [§ 999.9].")
    ans = Assistant(corpus, llm=fake).ask("How does the 34 hour restart work?", use_llm=True)
    assert ans.llm_text is None
    assert "§ 999.9" in ans.warnings[0] and ans.summary.startswith("Closest match")


def test_llm_answer_withheld_without_citations(corpus):
    ans = Assistant(corpus, llm=FakeLLM("Just take 34 hours off.")).ask("34 hour restart", use_llm=True)
    assert ans.llm_text is None and "no § citations" in ans.warnings[0]


def test_llm_refusal_and_failure_paths(corpus):
    ans = Assistant(corpus, llm=FakeLLM(NOT_FOUND_MESSAGE)).ask("34 hour restart", use_llm=True)
    assert ans.llm_text == NOT_FOUND_MESSAGE and ans.warnings
    ans2 = Assistant(corpus, llm=BrokenLLM()).ask("34 hour restart", use_llm=True)
    assert ans2.mode == "extractive" and "TimeoutError" in ans2.warnings[0]


def test_llm_not_called_when_not_found(corpus):
    fake = FakeLLM("anything")
    ans = Assistant(corpus, llm=fake).ask("Recipe for chili", use_llm=True)
    assert not ans.found and fake.calls == []


def test_client_from_env_never_required():
    assert client_from_env({}) is None
    assert client_from_env({"ANTHROPIC_API_KEY": "test-key"}).name.startswith("anthropic/")
    assert client_from_env({"OPENAI_API_KEY": "test-key", "FMCSA_OPENAI_MODEL": "m"}).name == "openai/m"
