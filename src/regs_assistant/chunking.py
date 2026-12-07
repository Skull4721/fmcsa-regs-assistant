"""Turn parsed sections into retrieval chunks.

Paragraphs are placed in a tree by designation path. A chunk is the largest subtree that
fits in ``max_chars`` (normally a whole top-level paragraph such as § 395.3(a)). A subtree
that is too long is split into its children; each piece carries its ancestors' lead-in
text as ``context`` so it still reads correctly on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Chunk, Paragraph, Section

DEFAULT_MAX_CHARS = 1200
CONTEXT_CHARS = 300
MIN_OWN_CHARS = 80


@dataclass
class Node:
    path: tuple[str, ...]
    paras: list[Paragraph] = field(default_factory=list)
    children: dict[tuple[str, ...], Node] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "".join(f"({p})" for p in self.path)

    def all_paras(self) -> list[Paragraph]:
        out = list(self.paras)
        for child in self.children.values():
            out.extend(child.all_paras())
        return out

    def text(self) -> str:
        return "\n".join(p.text for p in self.all_paras())

    def own_text(self) -> str:
        return "\n".join(p.text for p in self.paras)


def _is_open_lead(p: Paragraph) -> bool:
    return not p.path and not p.is_note and p.text.rstrip().endswith((":", "—"))


def build_tree(paragraphs: list[Paragraph]) -> list[Node]:
    """Top-level containers in document order. Each container has path ()."""
    containers: list[Node] = []
    current: Node | None = None
    last: Node | None = None
    lead_open = False
    for p in paragraphs:
        if p.is_note:
            target = last or current
            if target is None:
                current = Node(())
                containers.append(current)
                target = current
            target.paras.append(p)
            continue
        if not p.path:
            current = Node((), [p])
            containers.append(current)
            last = current
            lead_open = _is_open_lead(p)
            continue
        if current is None or (current.paras and not lead_open):
            current = Node(())
            containers.append(current)
            lead_open = False
        node = current
        for i in range(1, len(p.path) + 1):
            key = p.path[:i]
            node = node.children.setdefault(key, Node(key))
        node.paras.append(p)
        last = node
    return containers


def _chunk_node(
    section: Section,
    node: Node,
    context: list[str],
    max_chars: int,
    as_of: str,
    labelled: bool = True,
) -> list[Chunk]:
    """``labelled=False`` for items listed under an undesignated definition: their "(1)" is
    relative to the definition, so it is not a valid section paragraph citation."""
    body = node.text()
    if not body.strip():
        return []
    label = node.label if labelled else ""
    if len(body) <= max_chars or not node.children:
        return [_make(section, label, body, context, as_of)]
    chunks: list[Chunk] = []
    own = node.own_text()
    if len(own) >= MIN_OWN_CHARS:
        chunks.append(_make(section, label, own, context, as_of))
    child_context = context + ([own[:CONTEXT_CHARS]] if own else [])
    # A definition ("<I>Term</I> means:") numbers its own items; a plain intro does not.
    child_labelled = labelled and not (node.paras and not node.path and node.paras[0].heading)
    for child in node.children.values():
        chunks.extend(_chunk_node(section, child, child_context, max_chars, as_of, child_labelled))
    return chunks


def _make(section: Section, label: str, text: str, context: list[str], as_of: str) -> Chunk:
    return Chunk(
        section=section.number,
        part=section.part,
        section_heading=section.heading,
        label=label,
        text=text,
        context=" … ".join(c for c in context if c),
        as_of=as_of,
    )


def chunk_section(section: Section, max_chars: int = DEFAULT_MAX_CHARS, as_of: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    for container in build_tree(list(section.paragraphs)):
        if not container.children and len(container.paras) == 1 and _is_open_lead(container.paras[0]):
            continue  # a bare "As used in this part ... mean:" line answers nothing by itself
        if container.paras:
            chunks.extend(_chunk_node(section, container, [], max_chars, as_of))
        else:
            for child in container.children.values():
                chunks.extend(_chunk_node(section, child, [], max_chars, as_of))
    return chunks


def chunk_sections(
    sections: list[Section], max_chars: int = DEFAULT_MAX_CHARS, as_of: str = ""
) -> list[Chunk]:
    out: list[Chunk] = []
    for s in sections:
        out.extend(chunk_section(s, max_chars=max_chars, as_of=as_of))
    return out
