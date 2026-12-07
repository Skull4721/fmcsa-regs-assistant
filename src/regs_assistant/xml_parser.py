"""Parse eCFR XML (versioner API format) into Section objects. Pure: takes a string."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from defusedxml.ElementTree import fromstring as safe_fromstring

from .designations import ITALIC_CLOSE, ITALIC_OPEN, Marker, Nester, parse_leading
from .models import Paragraph, Section

_WS = re.compile(r"\s+")
_HEAD_RE = re.compile(r"^§\s*(\d+\.\d+)\s+(.*)$")
_ITALIC_TAGS = {"I", "E"}


def _marked_text(elem: ET.Element) -> str:
    """Text of an element with italic runs wrapped in marker characters."""
    parts: list[str] = [elem.text or ""]
    for child in elem:
        inner = _marked_text(child)
        if child.tag in _ITALIC_TAGS:
            parts.append(f"{ITALIC_OPEN}{inner}{ITALIC_CLOSE}")
        else:
            parts.append(inner)
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(marked: str) -> str:
    text = marked.replace(ITALIC_OPEN, "").replace(ITALIC_CLOSE, "")
    return _WS.sub(" ", text).strip()


def _first_marker(marked: str) -> Marker | None:
    markers, _, _ = parse_leading(_WS.sub(" ", marked).strip())
    return markers[0] if markers else None


def parse_section(div8: ET.Element, part: str, subpart: str = "") -> Section:
    head_el = div8.find("HEAD")
    head = _clean(_marked_text(head_el)) if head_el is not None else ""
    m = _HEAD_RE.match(head)
    number = div8.get("N") or (m.group(1) if m else "")
    heading = m.group(2) if m else head

    # Collect paragraph-like children in order (P, and P inside NOTE).
    items: list[tuple[str, bool]] = []
    amendment = ""
    for child in div8:
        if child.tag == "P":
            items.append((_marked_text(child), False))
        elif child.tag == "NOTE":
            for p in child.iter("P"):
                items.append((_marked_text(p), True))
        elif child.tag == "CITA":
            amendment = _clean(_marked_text(child))

    nester = Nester()
    paragraphs: list[Paragraph] = []
    for idx, (marked, is_note) in enumerate(items):
        text = _clean(marked)
        if not text:
            continue
        if is_note:
            # Notes keep the path of the paragraph they follow; they never change nesting.
            path = paragraphs[-1].path if paragraphs else ()
            paragraphs.append(Paragraph(path=path, text=text, is_note=True))
            continue
        normalized = _WS.sub(" ", marked).strip()
        markers, para_heading, _ = parse_leading(normalized)
        if not markers:
            nester.reset()
            paragraphs.append(Paragraph(path=(), text=text, heading=_leading_italic(normalized)))
            continue
        nxt = next((_first_marker(m) for m, note in items[idx + 1 :] if not note), None)
        path = nester.resolve(markers, nxt)
        start = max(len(path) - len(markers) + 1, 1)
        paragraphs.append(Paragraph(path=path, text=text, heading=para_heading, start_depth=start))
    return Section(
        part=part,
        number=number,
        heading=heading,
        paragraphs=tuple(paragraphs),
        subpart=subpart,
        amendment_note=amendment,
    )


def _leading_italic(marked: str) -> str:
    if marked.startswith(ITALIC_OPEN) and ITALIC_CLOSE in marked:
        return marked[1 : marked.index(ITALIC_CLOSE)].strip()
    return ""


def parse_xml(xml_text: str) -> list[Section]:
    """Parse any eCFR XML fragment (title, part, subpart or single section)."""
    root = safe_fromstring(xml_text)  # downloaded XML is untrusted: no entities/DTDs
    sections: list[Section] = []
    _walk(root, part="", subpart="", out=sections)
    return sections


def _walk(elem: ET.Element, part: str, subpart: str, out: list[Section]) -> None:
    typ = elem.get("TYPE", "")
    if typ == "PART":
        part = elem.get("N", part)
    elif typ == "SUBPART":
        head = elem.find("HEAD")
        subpart = _clean(_marked_text(head)) if head is not None else elem.get("N", "")
    if elem.tag == "DIV8" and typ == "SECTION":
        number = elem.get("N", "")
        section_part = part or number.split(".")[0]
        out.append(parse_section(elem, section_part, subpart))
        return
    for child in elem:
        _walk(child, part, subpart, out)
