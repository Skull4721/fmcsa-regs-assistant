"""Load the regulation corpus from a directory of eCFR XML files plus an optional manifest."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .chunking import chunk_sections
from .models import Corpus
from .xml_parser import parse_xml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = PACKAGE_ROOT / "data" / "corpus"


def corpus_dir() -> Path:
    return Path(os.environ.get("FMCSA_CORPUS_DIR", DEFAULT_CORPUS_DIR))


def load_corpus(directory: Path | str | None = None) -> Corpus:
    d = Path(directory) if directory else corpus_dir()
    files = sorted(d.glob("part-*.xml"))
    if not files:
        raise FileNotFoundError(f"no part-*.xml files in {d}")
    manifest_path = d / "manifest.json"
    meta = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    as_of = meta.get("as_of", "")
    sections = []
    for f in files:
        sections.extend(parse_xml(f.read_text(encoding="utf-8")))
    sections.sort(key=lambda s: tuple(int(x) for x in s.number.split(".")))
    chunks = chunk_sections(sections, as_of=as_of)
    return Corpus(
        sections=sections,
        chunks=chunks,
        as_of=as_of,
        source=meta.get("source", "eCFR"),
        license=meta.get("license", ""),
        meta=meta,
    )


@lru_cache(maxsize=4)
def cached_corpus(directory: str) -> Corpus:
    return load_corpus(directory)
