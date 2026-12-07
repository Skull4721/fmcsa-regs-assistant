from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from regs_assistant.__main__ import EVAL_FILE, main
from regs_assistant.evaluation import EvalQuestion, evaluate, load_questions, rank_of_first_relevant
from regs_assistant.ingest import ingest, part_url, title_as_of
from regs_assistant.retriever import Retriever
from regs_assistant.web import app

BASELINE = json.loads((Path(__file__).parents[1] / "data" / "eval" / "baseline.json").read_text())
MARGIN = 0.03


# --- evaluation harness -----------------------------------------------------------------
def test_rank_of_first_relevant():
    assert rank_of_first_relevant(["a", "b", "c"], ("c",)) == 3
    assert rank_of_first_relevant(["a"], ("z",)) is None


def test_eval_set_shape():
    qs = load_questions(EVAL_FILE)
    in_scope = [q for q in qs if q.expected]
    assert len(in_scope) >= 40
    assert len({q.id for q in qs}) == len(qs)


def test_evaluate_counts_with_tiny_set(retriever):
    qs = [
        EvalQuestion("a", "34 hour restart", ("395.3",)),
        EvalQuestion("b", "34 hour restart", ("392.16",)),  # deliberately wrong expectation
        EvalQuestion("c", "Recipe for chili", ()),
    ]
    rep = evaluate(retriever, qs)
    assert rep.n_in_scope == 2 and rep.n_out_of_scope == 1
    assert rep.hit_at_1 == 0.5 and rep.refused_out_of_scope == 1.0
    assert any(m["id"] == "b" for m in rep.misses)


def test_retrieval_quality_does_not_regress(corpus):
    """CI gate: hit@3 and MRR must stay within MARGIN of the measured baseline."""
    rep = evaluate(Retriever(corpus.chunks), load_questions(EVAL_FILE))
    assert rep.hit_at_3 >= BASELINE["hit_at_3"] - MARGIN
    assert rep.mrr >= BASELINE["mrr"] - MARGIN
    assert rep.refused_out_of_scope >= BASELINE["refused_out_of_scope"] - MARGIN


# --- ingestion with a fake fetcher ------------------------------------------------------
def test_ingest_with_fake_fetcher(tmp_path):
    xml = (Path(__file__).parents[1] / "data" / "corpus" / "part-392.xml").read_bytes()
    seen = []

    def fake_fetch(url: str) -> bytes:
        seen.append(url)
        if url.endswith("titles.json"):
            return json.dumps({"titles": [{"number": 49, "up_to_date_as_of": "2026-12-03"}]}).encode()
        return xml

    manifest = ingest(tmp_path, ("392",), fetcher=fake_fetch)
    assert manifest["as_of"] == "2026-12-03"
    assert (tmp_path / "part-392.xml").exists() and (tmp_path / "manifest.json").exists()
    assert seen[1] == part_url("2026-12-03", "392")
    assert {s["section"] for s in manifest["sections"]} >= {"392.3", "392.82"}


def test_title_as_of_missing_title():
    with pytest.raises(ValueError):
        title_as_of(lambda url: json.dumps({"titles": []}).encode())


# --- web --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_home_page_lists_examples(client):
    r = client.get("/")
    assert r.status_code == 200 and "Try one" in r.text and "2026-12-03" in r.text


def test_answer_page_shows_citation_cards(client):
    r = client.get("/", params={"q": "How does the 34 hour restart work?"})
    assert "§ 395.3" in r.text and "<mark>" in r.text and "Read on eCFR" in r.text
    assert "Not legal advice" in r.text


def test_not_found_page(client):
    r = client.get("/", params={"q": "What is the speed limit for trucks in Texas?"})
    assert "I can't find that in the regulations." in r.text


def test_query_text_is_escaped(client):
    r = client.get("/", params={"q": "<script>alert(1)</script>"})
    assert "<script>alert(1)</script>" not in r.text


def test_api_endpoints(client):
    d = client.get("/api/ask", params={"q": "DOT physical every 24 months"}).json()
    assert d["found"] and d["passages"][0]["citation"].startswith("§ 391.45")
    assert client.get("/api/ask").status_code == 422
    secs = client.get("/api/sections").json()
    assert secs["as_of"] == "2026-12-03" and len(secs["sections"]) == 23
    assert client.get("/healthz").json()["status"] == "ok"


# --- CLI --------------------------------------------------------------------------------
def test_cli_ask_and_eval(capsys, tmp_path):
    assert main(["ask", "Can", "I", "text", "while", "driving?"]) == 0
    out = capsys.readouterr().out
    assert "§ 392.80" in out and "Not legal advice" in out
    assert main(["ask", "--json", "Recipe for chili"]) == 0
    assert json.loads(capsys.readouterr().out)["found"] is False
    report = tmp_path / "r.json"
    assert main(["eval", "--no-synonyms", "--out", str(report)]) == 0
    data = json.loads(report.read_text())
    assert data["synonyms"] is False and 0 <= data["hit_at_3"] <= 1
