from __future__ import annotations

from regs_assistant.chunking import build_tree, chunk_section
from regs_assistant.models import Chunk, Paragraph, Section


def _sec(paras, number="1.1"):
    return Section(part="1", number=number, heading="Test.", paragraphs=tuple(paras))


def P(path, text, **kw):
    return Paragraph(path=tuple(path), text=text, **kw)


def test_small_top_level_paragraph_is_one_chunk():
    s = _sec([P("a", "(a) Lead:"), P(("a", "1"), "(1) one."), P(("a", "2"), "(2) two."), P("b", "(b) B.")])
    chunks = chunk_section(s)
    assert [c.label for c in chunks] == ["(a)", "(b)"]
    assert chunks[0].text == "(a) Lead:\n(1) one.\n(2) two."


def test_long_paragraph_splits_into_children_with_context():
    long = "x " * 400
    s = _sec(
        [
            P("a", "(a) Lead in text that introduces the list:"),
            P(("a", "1"), "(1) " + long),
            P(("a", "2"), "(2) " + long),
        ]
    )
    chunks = chunk_section(s, max_chars=500)
    assert [c.label for c in chunks] == ["(a)(1)", "(a)(2)"]  # lead is short, folded into context
    assert all(c.context.startswith("(a) Lead in text") for c in chunks)


def test_definition_items_are_not_labelled_as_section_paragraphs():
    long = "y " * 400
    s = _sec([P((), "Term means:", heading="Term"), P(("1",), "(1) " + long), P(("2",), "(2) " + long)])
    chunks = chunk_section(s, max_chars=500)
    assert all(c.label == "" for c in chunks)
    assert chunks[0].context == "Term means:"


def test_bare_intro_line_is_dropped():
    s = _sec(
        [
            P((), "As used in this part, the following words mean:"),
            P((), "Thing means a thing.", heading="Thing"),
        ]
    )
    chunks = chunk_section(s)
    assert len(chunks) == 1 and chunks[0].text == "Thing means a thing."


def test_note_attaches_to_previous_node():
    tree = build_tree([P("a", "(a) A."), P("a", "Note text", is_note=True), P("b", "(b) B.")])
    assert tree[0].children[("a",)].paras[1].is_note


def test_chunk_ids_unique_and_urls(corpus):
    ids = [c.id for c in corpus.chunks]
    assert len(ids) == len(set(ids))
    c = next(c for c in corpus.chunks if c.id == "395.3(a)(2)")
    assert c.url == "https://www.ecfr.gov/current/title-49/section-395.3#p-395.3(a)(2)"
    assert c.citation == "§ 395.3(a)(2)"
    assert c.as_of == "2026-12-03"


def test_chunks_stay_reasonably_small(corpus):
    assert max(len(c.text) for c in corpus.chunks) <= 1200


def test_unlabelled_chunk_id_and_url():
    c = Chunk(
        section="395.2", part="395", section_heading="Definitions.", label="", text="Driving time means all"
    )
    assert c.id == "395.2#driving-time-means-all"
    assert c.url.endswith("section-395.2")
