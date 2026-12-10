"""Numbers as they are written in prose: with a unit, and as ranges.

Works on the text itself, so it does not depend on how the tokenizer cut "mi)" or a
minus sign.
"""

import re
from collections.abc import Sequence

from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan

NUMBER_LABELS = frozenset({"CARDINAL", "QUANTITY"})
RANGE_LABELS = frozenset({"CARDINAL", "QUANTITY", "PERCENT", "MONEY", "DATE"})
HYPHEN_RANGE_LABELS = frozenset({"QUANTITY", "PERCENT", "MONEY"})  # "555-1234" is no range
# The unit follows on the same line; squared and cubed forms are tried before the plain one.
UNIT = re.compile(
    r"[ \t]?(?:(?:sq|cu)\.?[ \t](?:mi|km|ft|yd|in|m)|\u00b0[ \t]?[CF]|lbs?|oz|mi|ft|cm|mm"
    r"|km[23\u00b2\u00b3]|m[23\u00b2\u00b3]|km|kg|ml|m)(?![A-Za-z0-9\u00b2\u00b3])"
)
RANGE = re.compile(
    r"^([$\u20ac\u00a3]?\d[\d,.]*)(\s*[\u2013-]\s*|\s+(?:to|and|or)\s+)([$\u20ac\u00a3]?\d.*)$"
)
MONTH = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b", re.IGNORECASE)


def with_units(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """Every bare number followed by a unit becomes one quantity ("12,248 sq mi")."""
    grown: list[Banded] = []
    for span, band in spans:
        unit = UNIT.match(text, span.end) if span.label in NUMBER_LABELS else None
        if unit and text[span.end - 1].isdigit():
            span = RawSpan(start=span.start, end=unit.end(), label="QUANTITY")
        grown.append((span, band))
    return [
        item
        for item in grown
        if not any(_swallows(other[0], item[0]) for other in grown if other is not item)
    ]


def _swallows(outer: RawSpan, inner: RawSpan) -> bool:
    return outer.start <= inner.start and inner.end <= outer.end and outer.length > inner.length


def split_ranges(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """A range of numbers ("22-23%") is two entities, each with the label of the whole."""
    result: list[Banded] = []
    for span, band in spans:
        result.extend((part, band) for part in _range_parts(text, span))
    return result


def _range_parts(text: str, span: RawSpan) -> list[RawSpan]:
    value = text[span.start : span.end]
    found = RANGE.match(value) if span.label in RANGE_LABELS else None
    if not found:
        return [span]
    if found.group(2).strip() == "-" and span.label not in HYPHEN_RANGE_LABELS:
        return [span]
    if span.label == "DATE" and MONTH.search(value):
        return [span]  # "12-14 May 2025" is one period
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label=span.label),
        RawSpan(start=span.start + found.start(3), end=span.end, label=span.label),
    ]
