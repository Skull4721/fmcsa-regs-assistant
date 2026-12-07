"""Infer CFR paragraph nesting from flat <P> designations.

eCFR XML stores paragraphs flat; nesting lives only in the markers:
level 1 (a), level 2 (1), level 3 (i), level 4 (A), level 5 italic (1), level 6 italic (i).
"(i)" is ambiguous (letter i vs roman one), as are (v), (x), (l). We resolve that with the
current stack, chained markers inside the same paragraph, and a one-paragraph lookahead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ITALIC_OPEN = "⟨"  # marks <I> in the intermediate text
ITALIC_CLOSE = "⟩"

_ROMAN_RE = re.compile(r"^(?=[ivxl]+$)l?x{0,3}(ix|iv|v?i{0,3})$")
_MARKER_RE = re.compile(r"\(\s*(" + ITALIC_OPEN + r")?([a-zA-Z]{1,5}|\d{1,3})(" + ITALIC_CLOSE + r")?\s*\)")
_HEADING_RE = re.compile(ITALIC_OPEN + r"([^" + ITALIC_CLOSE + r"]+)" + ITALIC_CLOSE)

LOWER, DIGIT, ROMAN, UPPER, IDIGIT, IROMAN = 1, 2, 3, 4, 5, 6


@dataclass(frozen=True)
class Marker:
    token: str
    italic: bool


def is_roman(token: str) -> bool:
    return bool(token) and bool(_ROMAN_RE.match(token))


def roman_to_int(token: str) -> int:
    values = {"i": 1, "v": 5, "x": 10, "l": 50}
    total = 0
    for i, ch in enumerate(token):
        v = values[ch]
        total += -v if i + 1 < len(token) and values[token[i + 1]] > v else v
    return total


def candidate_levels(m: Marker) -> list[int]:
    t = m.token
    if t.isdigit():
        return [IDIGIT] if m.italic else [DIGIT]
    if t.isupper():
        return [UPPER]
    if m.italic:
        return [IROMAN] if is_roman(t) else [LOWER]
    levels = []
    if len(t) == 1 or (len(t) == 2 and t[0] == t[1]):  # (a) ... (z), (aa)
        levels.append(LOWER)
    if is_roman(t):
        levels.append(ROMAN)
    return levels or [LOWER]


def ordinal(token: str, level: int) -> int:
    if level in (DIGIT, IDIGIT):
        return int(token)
    if level in (ROMAN, IROMAN):
        return roman_to_int(token)
    t = token.lower()
    return (ord(t[0]) - 96) + 26 * (len(t) - 1)


def parse_leading(marked: str) -> tuple[list[Marker], str, str]:
    """Split a paragraph's marked text into (markers, first italic heading, remaining text)."""
    markers: list[Marker] = []
    heading = ""
    pos = 0
    while True:
        while pos < len(marked) and marked[pos] in " —-":
            pos += 1
        m = _MARKER_RE.match(marked, pos)
        if m:
            markers.append(Marker(m.group(2), bool(m.group(1))))
            pos = m.end()
            continue
        h = _HEADING_RE.match(marked, pos)
        if h and markers:
            # A heading may be followed by another marker: "(g) Sleeper berths—(1) ..."
            after = h.end()
            look = after
            while look < len(marked) and marked[look] in " —-":
                look += 1
            if not heading:
                heading = h.group(1).strip()
            if _MARKER_RE.match(marked, look):
                pos = look
                continue
        break
    return markers, heading, marked[pos:]


class Nester:
    """Stateful designation resolver for one section."""

    def __init__(self) -> None:
        self.stack: list[tuple[int, str]] = []  # (level, token)

    def reset(self) -> None:
        self.stack = []

    def _deepest(self) -> int:
        return self.stack[-1][0] if self.stack else 0

    def _plausible(self, token: str, level: int) -> bool:
        for lvl, tok in self.stack:
            if lvl == level:
                return ordinal(token, level) == ordinal(tok, level) + 1
        return ordinal(token, level) == 1 and level > self._deepest()

    def resolve(self, markers: list[Marker], next_first: Marker | None = None) -> tuple[str, ...]:
        if not markers:
            return tuple(tok for _, tok in self.stack)
        first = markers[0]
        cands = candidate_levels(first)
        plausible = [lv for lv in cands if self._plausible(first.token, lv)]
        if len(plausible) > 1:
            # Letter (i) vs roman (i): if the next paragraph continues as roman (ii), pick roman.
            nxt_is_roman_ii = next_first is not None and next_first.token == "ii"  # noqa: S105 - not a password
            level = ROMAN if nxt_is_roman_ii and ROMAN in plausible else LOWER
        elif plausible:
            level = plausible[0]
        else:
            level = cands[-1] if self._deepest() >= cands[-1] - 1 else cands[0]
        self._push(level, first.token)
        for m in markers[1:]:
            prev = self._deepest()
            options = [lv for lv in candidate_levels(m) if lv > prev] or candidate_levels(m)
            self._push(options[0], m.token)
        return tuple(tok for _, tok in self.stack)

    def _push(self, level: int, token: str) -> None:
        self.stack = [(lv, tok) for lv, tok in self.stack if lv < level]
        self.stack.append((level, token))
