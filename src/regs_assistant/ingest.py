"""Download FMCSR parts from the eCFR versioner API and save them as part-NNN.xml.

    python -m regs_assistant ingest --out data/raw --parts 382 383 391 392 393 395 396

Then point the app at it: FMCSA_CORPUS_DIR=data/raw. Network I/O is isolated in ``fetch``
so the rest can be tested with a fake fetcher.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path

from .xml_parser import parse_xml

API = "https://www.ecfr.gov/api/versioner/v1"
DEFAULT_PARTS = ("382", "383", "391", "392", "393", "395", "396")
USER_AGENT = "fmcsa-regs-assistant/1.0 (+https://github.com/)"

Fetcher = Callable[[str], bytes]


def fetch(url: str) -> bytes:  # pragma: no cover - network
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def title_as_of(fetcher: Fetcher, title: int = 49) -> str:
    data = json.loads(fetcher(f"{API}/titles.json"))
    for t in data["titles"]:
        if t["number"] == title:
            return t["up_to_date_as_of"]
    raise ValueError(f"title {title} not listed")


def part_url(as_of: str, part: str, title: int = 49) -> str:
    return f"{API}/full/{as_of}/title-{title}.xml?part={part}"


def ingest(
    out_dir: Path | str,
    parts: tuple[str, ...] = DEFAULT_PARTS,
    fetcher: Fetcher = fetch,
    as_of: str | None = None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    as_of = as_of or title_as_of(fetcher)
    sections_meta = []
    for part in parts:
        url = part_url(as_of, part)
        xml = fetcher(url).decode("utf-8")
        sections = parse_xml(xml)  # fail fast on malformed downloads
        (out / f"part-{part}.xml").write_text(xml, encoding="utf-8")
        sections_meta += [{"section": s.number, "source_url": url} for s in sections]
    manifest = {
        "title": 49,
        "as_of": as_of,
        "retrieved_on": date.today().isoformat(),
        "source": "Electronic Code of Federal Regulations (eCFR), Office of the Federal Register / GPO",
        "source_api": f"{API}/full/{as_of}/title-49.xml",
        "license": "Public domain. The CFR is a work of the United States Government (17 U.S.C. 105).",
        "capture_method": "Downloaded from the eCFR versioner API by regs_assistant.ingest.",
        "sections": sections_meta,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
