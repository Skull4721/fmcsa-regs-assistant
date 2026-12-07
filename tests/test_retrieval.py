from __future__ import annotations

import pytest

from regs_assistant.bm25 import BM25
from regs_assistant.embeddings import HashingEmbedder, cosine, embedder_from_name
from regs_assistant.retriever import Retriever, Thresholds
from regs_assistant.synonyms import normalize_query
from regs_assistant.text import stem, tokenize


# --- text -------------------------------------------------------------------------------
def test_tokenize_keeps_numbers_and_decimals():
    assert tokenize("Alcohol concentration of 0.04 or greater") == [
        "alcohol",
        "concentration",
        "0.04",
        "greater",
    ]


def test_tokenize_keeps_domain_words_like_off_and_on():
    assert "off" in tokenize("10 hours off duty") and "on" in tokenize("on duty")


@pytest.mark.parametrize(
    "word,expected",
    [
        ("hours", "hour"),
        ("driving", "driv"),
        ("berths", "berth"),
        ("bus", "bus"),
        ("supplies", "supply"),
        ("34", "34"),
    ],
)
def test_stem(word, expected):
    assert stem(word) == expected


# --- synonyms ---------------------------------------------------------------------------
def test_restart_vocabulary_maps_to_reg_wording():
    nq = normalize_query("How does the 34-hr restart work?")
    assert any("34 or more consecutive hours" in e for e in nq.expansions)
    assert nq.text.startswith("how does the 34 hour restart")


def test_split_sleeper_and_dot_physical():
    assert any("sleeper berth" in e for e in normalize_query("split sleeper 7/3").expansions)
    assert any("medically examined" in e for e in normalize_query("When is my DOT physical due").expansions)


def test_pretrip_and_on_duty_not_driving():
    assert any("driver inspection" in e for e in normalize_query("pre-trip").expansions)
    assert any("on-duty time" in e for e in normalize_query("on duty not driving").expansions)


def test_word_boundaries_prevent_false_matches():
    # "ice" must not fire inside "service", "text" must not fire inside "context"
    nq = normalize_query("service context")
    assert nq.expansions == ()


def test_custom_and_disabled_synonyms():
    assert normalize_query("34 restart", synonyms={}).expansions == ()
    nq = normalize_query("reefer", synonyms={("reefer",): "refrigerated"})
    assert nq.expansions == ("refrigerated",) and nq.matched == (("reefer",),)


def test_decimal_survives_cleaning():
    assert "0.04" in normalize_query("Is 0.04 the limit?").text


# --- BM25 -------------------------------------------------------------------------------
def test_bm25_ranks_matching_doc_first_and_respects_weights():
    docs = [["sleeper", "berth"], ["alcohol", "test"], ["sleeper", "alcohol"]]
    bm = BM25(docs)
    s = bm.scores({"sleeper": 1.0, "berth": 1.0})
    assert s.index(max(s)) == 0
    assert bm.scores({"zzz": 1.0}) == [0.0, 0.0, 0.0]
    assert bm.score({"alcohol": 0.5}, 1) == pytest.approx(bm.score({"alcohol": 1.0}, 1) / 2)
    assert bm.max_term_score("alcohol") > 0


@pytest.mark.parametrize(
    "question,section",
    [
        ("How does the 34 hour restart work?", "395.3"),
        ("split sleeper berth rules", "395.1"),
        ("hand-held mobile telephone while driving", "392.82"),
        ("alcohol concentration 0.04", "382.201"),
        ("what does the driver vehicle inspection report cover", "396.11"),
    ],
)
def test_known_queries_rank_expected_section_in_top3(retriever, question, section):
    assert section in retriever.search(question).sections[:3]


def test_section_ranking_is_deduplicated(retriever):
    secs = retriever.search("sleeper berth", k=10).sections
    assert len(secs) == len(set(secs))


# --- not found threshold ----------------------------------------------------------------
@pytest.mark.parametrize(
    "q", ["Recipe for chili", "What is the IFTA fuel tax filing deadline?", "", "the of and"]
)
def test_off_topic_questions_are_refused(retriever, q):
    assert retriever.search(q).found is False


def test_in_scope_question_is_found(retriever):
    res = retriever.search("How many hours can I drive after 10 hours off duty?")
    assert res.found and res.hits[0].coverage >= 0.5


def test_threshold_is_configurable(corpus):
    strict = Retriever(corpus.chunks, thresholds=Thresholds(min_score=1000))
    res = strict.search("34 hour restart")
    assert not res.found and "threshold" in res.reason
    picky = Retriever(corpus.chunks, thresholds=Thresholds(min_score=0, min_coverage=1.01))
    assert "key words" in picky.search("34 hour restart").reason


def test_empty_corpus():
    assert Retriever([]).search("anything").found is False


# --- embeddings -------------------------------------------------------------------------
def test_hashing_embedder_is_deterministic_and_normalized():
    e = HashingEmbedder(dims=64)
    a, b = e.embed(["sleeper berth", "sleeper berth"])
    assert a == b and cosine(a, b) == pytest.approx(1.0)
    assert cosine([0.0], [1.0]) == 0.0


def test_hybrid_mode_runs_and_reports_mode(corpus):
    r = Retriever(corpus.chunks, embedder=HashingEmbedder())
    res = r.search("34 hour restart")
    assert r.mode.startswith("hybrid") and res.hits[0].dense is not None
    assert "395.3" in res.sections[:3]


def test_embedder_from_name():
    assert embedder_from_name(None) is None
    assert embedder_from_name("bm25") is None
    assert isinstance(embedder_from_name("hashing"), HashingEmbedder)
    with pytest.raises(ValueError):
        embedder_from_name("bogus")
