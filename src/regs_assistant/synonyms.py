"""Map trucker and dispatcher vocabulary onto the words the regulations actually use.

Each rule: phrases a driver might type -> the regulation's own wording. Expansions are added
to the query (the original words are kept), with a lower weight than the original terms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SYNONYMS: dict[tuple[str, ...], str] = {
    (
        "34 restart",
        "34 hour restart",
        "34hr restart",
        "restart",
        "reset",
        "weekly reset",
    ): "off-duty period of 34 or more consecutive hours 7 consecutive days 8 consecutive days",
    (
        "split sleeper",
        "sleeper split",
        "split berth",
        "split break",
        "7 3 split",
        "8 2 split",
    ): "sleeper berth two periods 7 consecutive hours rest period",
    ("sleeper", "bunk"): "sleeper berth",
    (
        "dot physical",
        "med card",
        "medical card",
        "physical",
        "medical certificate",
        "medical exam",
    ): "medically examined certified physically qualified medical examiner's certificate",
    (
        "pre trip",
        "pretrip",
        "pre trip inspection",
    ): "driver inspection before driving safe operating condition",
    (
        "post trip",
        "posttrip",
        "dvir",
        "vehicle inspection report",
        "write up",
        "defect report",
    ): "driver vehicle inspection report defect deficiency",
    ("on duty not driving", "ondnd", "line 4"): "on-duty time on-duty not driving",
    ("logbook", "log book", "logs", "paper logs", "paper log", "log", "rods"): "record of duty status",
    ("eld", "e log", "elog", "e logs", "electronic log"): "electronic logging device ELD",
    ("11 hour", "11 hours", "drive time", "driving limit"): "driving time 11 hours",
    ("14 hour", "14 hour clock", "14 hour rule", "clock"): "14 consecutive hours after coming on-duty",
    (
        "30 minute break",
        "30 min break",
        "half hour break",
        "break",
        "rest break",
    ): "30-minute interruption driving status",
    (
        "70 hour",
        "70 hours",
        "60 hour",
        "60 hours",
        "weekly limit",
        "cycle",
        "recap",
    ): "on duty 70 hours 8 consecutive days 60 hours 7 consecutive days",
    (
        "short haul",
        "local driver",
        "local route",
        "150 mile",
        "150 air mile",
    ): "150 air-mile radius short-haul work reporting location",
    ("bad weather", "snow", "ice", "fog", "traffic jam"): "adverse driving conditions two additional hours",
    ("drink", "drinking", "beer", "booze", "liquor", "drunk"): "alcohol",
    ("bac", "blood alcohol", "legal limit", "breathalyzer"): "alcohol concentration 0.04",
    ("weed", "marijuana", "pot", "cocaine", "drugs", "drug"): "controlled substance Schedule I",
    ("drug test", "piss test", "urine test"): "controlled substances test",
    ("refuse test", "refused test", "refuse a test", "skip test"): "refuse to submit test",
    (
        "prescription",
        "prescribed",
        "meds",
        "medication",
    ): "prescribed licensed medical practitioner therapeutic drug use",
    ("text", "texting", "txt"): "texting while driving",
    ("cell phone", "cellphone", "phone", "mobile phone", "handheld"): "hand-held mobile telephone",
    ("seatbelt", "seat belt", "buckle up", "belted"): "seat belt assembly restrained",
    ("out of service", "oos", "shut down", "put out of service"): "ordered out of service",
    ("tired", "fatigued", "sleepy", "exhausted", "sick", "ill"): "fatigue illness impaired alertness",
    ("how old", "age", "minimum age", "underage"): "at least 21 years old",
    ("english", "speak english", "elp"): "read and speak the English language",
    ("team driver", "team drivers", "co driver", "codriver", "team"): "two-driver operations co-driver",
    ("bus", "motorcoach", "passengers"): "passenger-carrying commercial motor vehicle",
    (
        "16 hour",
        "16 hour exception",
        "big day",
    ): "16 hours after coming on duty five duty tours normal work reporting location",
    ("deadhead", "riding along", "passenger seat"): "riding in the passenger seat traveling",
    ("cmv", "truck", "semi", "rig", "tractor trailer"): "commercial motor vehicle",
    ("dispatch", "dispatcher", "company", "carrier"): "motor carrier",
    ("how long keep", "keep records", "retain"): "retain retention period months",
    ("tamper", "tampering", "unplug eld", "jam"): "tamper disable ELD",
    ("hours of service", "hos"): "driving time on duty hours",
    ("no cdl", "non cdl", "without a cdl"): "commercial driver's license is not required",
}


@dataclass(frozen=True)
class NormalizedQuery:
    original: str
    text: str  # cleaned original text (lowercase, hyphens -> spaces)
    expansions: tuple[str, ...] = ()
    matched: tuple[tuple[str, ...], ...] = ()  # phrases that fired, aligned with ``expansions``
    meta: dict = field(default_factory=dict, compare=False)

    @property
    def expanded_text(self) -> str:
        return " ".join((self.text, *self.expansions)).strip()


_CLEAN_RE = re.compile(r"[^a-z0-9.\s']")


def _clean(text: str) -> str:
    t = text.lower().replace("’", "'").replace("-", " ").replace("/", " ")
    t = _CLEAN_RE.sub(" ", t)
    t = re.sub(r"(\d)\s*(hr|hrs)\b", r"\1 hour", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # drop sentence periods, keep 0.04
    return re.sub(r"\s+", " ", t).strip()


def normalize_query(query: str, synonyms: dict[tuple[str, ...], str] | None = None) -> NormalizedQuery:
    table = SYNONYMS if synonyms is None else synonyms
    text = _clean(query)
    padded = f" {text} "
    expansions: list[str] = []
    matched: list[tuple[str, ...]] = []
    for phrases, expansion in table.items():
        hits = tuple(p for p in phrases if f" {_clean(p)} " in padded)
        if hits:
            expansions.append(expansion)
            matched.append(hits)
    return NormalizedQuery(original=query, text=text, expansions=tuple(expansions), matched=tuple(matched))
