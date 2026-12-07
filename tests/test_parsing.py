"""XML parsing and paragraph-nesting inference."""

from __future__ import annotations

import pytest

from regs_assistant.designations import (
    IDIGIT,
    LOWER,
    ROMAN,
    Marker,
    Nester,
    candidate_levels,
    is_roman,
    parse_leading,
    roman_to_int,
)
from regs_assistant.xml_parser import parse_xml

SAMPLE = """<DIV5 N="999" TYPE="PART"><DIV6 N="A" TYPE="SUBPART"><HEAD>Subpart A—Test</HEAD>
<DIV8 N="999.1" TYPE="SECTION"><HEAD>§ 999.1 Sample rules.</HEAD>
<P>(a) <I>General.</I> (1) First rule.</P>
<P>(2) Second rule:</P>
<P>(i) Roman one;</P>
<P>(ii)(A) Chained upper;</P>
<P>(B) Upper two;</P>
<P>(<I>1</I>) Italic one.</P>
<P>(b) <I>Heading</I>—(1) <I>Sub heading.</I> Text.</P>
<NOTE><HED>Note:</HED><P>(1) a note that must not move the nesting.</P></NOTE>
<P>(2) Still under (b).</P>
<P>(c) Letter c.</P>
<P>(d) Letter d.</P>
<P>(e) Letter e.</P>
<P>(f) Letter f.</P>
<P>(g) Letter g.</P>
<P>(h) Letter h.</P>
<P>(i) Letter i, not roman.</P>
<CITA TYPE="N">[1 FR 1, Jan. 1, 2000]</CITA>
</DIV8></DIV6></DIV5>"""


@pytest.fixture()
def section():
    (s,) = parse_xml(SAMPLE)
    return s


def test_section_metadata(section):
    assert section.number == "999.1"
    assert section.part == "999"
    assert section.heading == "Sample rules."
    assert section.subpart == "Subpart A—Test"
    assert section.amendment_note.startswith("[1 FR 1")


def test_nesting_paths(section):
    labels = [p.label for p in section.paragraphs]
    assert labels == [
        "(a)(1)",
        "(a)(2)",
        "(a)(2)(i)",
        "(a)(2)(ii)(A)",
        "(a)(2)(ii)(B)",
        "(a)(2)(ii)(B)(1)",
        "(b)(1)",
        "(b)(1)",  # the note inherits the previous path
        "(b)(2)",
        "(c)",
        "(d)",
        "(e)",
        "(f)",
        "(g)",
        "(h)",
        "(i)",
    ]


def test_note_flag_and_heading(section):
    note = section.paragraphs[7]
    assert note.is_note
    assert section.paragraphs[0].heading == "General."
    assert section.paragraphs[6].heading == "Heading"


def test_chained_paragraph_start_depth(section):
    p = section.paragraphs[3]  # (ii)(A)
    assert p.path == ("a", "2", "ii", "A")
    assert p.level == 3


def test_text_is_tag_free_and_verbatim(section):
    assert section.paragraphs[5].text == "(1) Italic one."
    assert section.paragraphs[6].text == "(b) Heading—(1) Sub heading. Text."


def test_parse_leading_stops_at_body_text():
    markers, heading, rest = parse_leading("(3) ⟨Exception.⟩ A driver (a) here")
    assert [m.token for m in markers] == ["3"]
    assert heading == "Exception."
    assert rest.strip().startswith("⟨Exception")


@pytest.mark.parametrize(
    "token,expected", [("i", True), ("iv", True), ("xi", True), ("l", True), ("b", False)]
)
def test_is_roman(token, expected):
    assert is_roman(token) is expected


def test_roman_to_int():
    assert [roman_to_int(t) for t in ["i", "iv", "ix", "xi", "xiv"]] == [1, 4, 9, 11, 14]


def test_candidate_levels():
    assert candidate_levels(Marker("i", False)) == [LOWER, ROMAN]
    assert candidate_levels(Marker("1", True)) == [IDIGIT]


def test_ambiguous_i_uses_lookahead():
    n = Nester()
    n.resolve([Marker("h", False)])
    n.resolve([Marker("5", False)])
    # (i) after (h)(5): letter unless the next paragraph is (ii)
    assert n.resolve([Marker("i", False)], next_first=Marker("j", False)) == ("i",)
    n2 = Nester()
    n2.resolve([Marker("h", False)])
    n2.resolve([Marker("5", False)])
    assert n2.resolve([Marker("i", False)], next_first=Marker("ii", False)) == ("h", "5", "i")


def test_real_corpus_paths(corpus):
    by_num = {s.number: s for s in corpus.sections}
    labels = [p.label for p in by_num["395.1"].paragraphs]
    assert "(g)(1)(ii)(D)(2)" in labels
    assert "(i)" in labels  # State of Hawaii: a letter, not a roman numeral
    assert "(e)(1)(iii)(A)" in labels
    labels_8 = [p.label for p in by_num["395.8"].paragraphs]
    assert "(i)" in labels_8 and "(a)(1)(ii)(A)(4)" in labels_8


def test_corpus_metadata(corpus):
    assert corpus.as_of == "2026-12-03"
    assert "public domain" in corpus.license.lower()
    assert len(corpus.sections) == 23
