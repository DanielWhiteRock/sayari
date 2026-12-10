"""Pieces of one name that were found apart are joined into one span.

Only uncertain spans are joined; the label of the result is a hint for the classifier.
"""

import re
from collections.abc import Sequence

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan

LOW = NlpConfidence.LOW
CANDIDATE = "MISC"  # a capitalised phrase no model recognised
# Kinds of name that carry a number: a mission, a model, a product ("Apollo 11", "Boeing 747").
NUMBERED = frozenset({"MISC", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "FAC", "LAW"})
SHORT_NUMBER = re.compile(r"\d{1,3}[A-Za-z]?")
# Words that label a number instead of forming a name with it: the number stays a number.
LABEL_WORDS = frozenset(
    [
        "section",
        "chapter",
        "page",
        "figure",
        "table",
        "room",
        "gate",
        "step",
        "part",
        "item",
        "line",
        "row",
        "column",
        "invoice",
        "order",
        "number",
        "no",
        "note",
        "appendix",
        "exhibit",
        "schedule",
        "volume",
        "issue",
        "version",
        "phase",
        "level",
        "grade",
        "class",
        "group",
        "day",
        "week",
        "year",
        "age",
        "unit",
        "lot",
        "suite",
        "floor",
        "box",
        "article",
        "rule",
        "clause",
        "paragraph",
        "annex",
        "form",
        "case",
        "file",
        "ref",
        "reference",
        "account",
        "ticket",
        "seat",
        "platform",
        "track",
        "route",
        "highway",
    ]
)
OPEN_END = re.compile(r" of(?: the)?$")


def join_names(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """The spans in order, with neighbours that form one name joined."""
    result: list[Banded] = []
    for item in sorted(spans, key=lambda banded: banded[0].start):
        joined = _joined(text, result[-1], item) if result else None
        if joined:
            result[-1] = joined
        else:
            result.append(item)
    return result


def _joined(text: str, first: Banded, second: Banded) -> Banded | None:
    (a, a_band), (b, b_band) = first, second
    if a_band is not LOW or b_band is not LOW:
        return None
    if text[a.end : b.start] == " of the " and a.label == b.label == CANDIDATE:
        return RawSpan(start=a.start, end=b.end, label=CANDIDATE), LOW  # "Congress of the People"
    if text[a.end : b.start] != " ":
        return None
    if _is_numbered_name(text, a, b):
        return RawSpan(start=a.start, end=b.end, label=a.label), LOW
    if OPEN_END.search(text[a.start : a.end]) and text[b.start].isupper():
        return RawSpan(start=a.start, end=b.end, label=b.label), LOW
    return None


def is_label_word(word: str) -> bool:
    """ "Unit" or "Units" before a number labels it; it is not part of a name."""
    lowered = word.lower()
    return lowered in LABEL_WORDS or lowered.removesuffix("s") in LABEL_WORDS


def _is_numbered_name(text: str, name: RawSpan, number: RawSpan) -> bool:
    if name.label not in NUMBERED or number.label != "CARDINAL":
        return False
    last_word = text[name.start : name.end].split()[-1]
    return bool(SHORT_NUMBER.fullmatch(text[number.start : number.end])) and not is_label_word(
        last_word
    )
