"""Plain data types shared across the package."""

from __future__ import annotations

from dataclasses import dataclass, field

ECFR_BASE = "https://www.ecfr.gov/current/title-49"


@dataclass(frozen=True)
class Paragraph:
    """One <P> of a section, with its inferred designation path."""

    path: tuple[str, ...]  # e.g. ("g", "1", "ii") ; empty for undesignated text
    text: str  # plain text exactly as published (tags stripped)
    heading: str = ""  # italic paragraph heading, e.g. "Start of work shift."
    is_note: bool = False
    # Depth at which the paragraph *starts*. "(3) Driving time...(i) Driving time." has path
    # (a, 3, i) but starts at depth 2. -1 means "same as len(path)".
    start_depth: int = -1

    @property
    def label(self) -> str:
        return "".join(f"({p})" for p in self.path)

    @property
    def level(self) -> int:
        return self.start_depth if self.start_depth >= 0 else len(self.path)


@dataclass(frozen=True)
class Section:
    part: str
    number: str  # "395.3"
    heading: str  # "Maximum driving time for property-carrying vehicles."
    paragraphs: tuple[Paragraph, ...]
    subpart: str = ""
    amendment_note: str = ""

    @property
    def url(self) -> str:
        return f"{ECFR_BASE}/section-{self.number}"


@dataclass(frozen=True)
class Chunk:
    """The unit of retrieval: one top-level paragraph group (or a split of one)."""

    section: str
    part: str
    section_heading: str
    label: str  # "(a)(3)" ; "" for the section intro or an undesignated definition
    text: str  # verbatim regulation text of the chunk
    context: str = ""  # lead-in text of the parent paragraph(s), shown for reading context
    as_of: str = ""

    @property
    def id(self) -> str:
        return f"{self.section}{self.label}" if self.label else f"{self.section}#{_slug(self.text)}"

    @property
    def citation(self) -> str:
        return f"§ {self.section}{self.label}"

    @property
    def url(self) -> str:
        base = f"{ECFR_BASE}/section-{self.section}"
        return f"{base}#p-{self.section}{self.label}" if self.label else base

    @property
    def search_text(self) -> str:
        # Section heading counts twice: it is the most informative short text we have.
        return " ".join([self.section_heading, self.section_heading, self.context, self.text])


@dataclass
class Corpus:
    sections: list[Section]
    chunks: list[Chunk]
    as_of: str = ""
    source: str = ""
    license: str = ""
    meta: dict = field(default_factory=dict)


def _slug(text: str) -> str:
    words = [w for w in "".join(c if c.isalnum() else " " for c in text.lower()).split()][:4]
    return "-".join(words)
