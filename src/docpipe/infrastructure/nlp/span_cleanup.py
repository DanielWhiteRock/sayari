"""Tidy the statistical model's spans so that a token is the entity itself.

The model follows a newswire convention that keeps articles, possessives and
approximators inside a span ("the Curie Institute", "Tel Aviv's", "more than
30,000") and labels vague time words ("today") as dates. A stored token should
be the bare entity, so the same entity always has the same text.
"""

import re
from collections.abc import Sequence

from docpipe.infrastructure.nlp.band_merge import RawSpan

NUMERIC = frozenset({"CARDINAL", "MONEY", "PERCENT", "QUANTITY", "DATE", "TIME"})
ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
POSSESSIVE = re.compile(r"['’]s$")  # noqa: RUF001
APPROXIMATOR = re.compile(
    r"^(?:more than|less than|fewer than|at least|at most|up to|as many as|as much as|"
    r"over|under|about|around|roughly|nearly|almost|approximately|some|early|late|mid)\s+",
    re.IGNORECASE,
)
ABBREVIATIONS = frozenset(
    {
        "inc", "corp", "co", "ltd", "llc", "plc", "gmbh", "bros", "jr", "sr", "dr", "mr", "mrs",
        "ms", "prof", "st", "ave", "blvd", "rd", "mt", "ft", "no", "vs", "etc", "jan", "feb",
        "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "am", "pm",
    }
)  # fmt: skip
YEAR_RANGE = re.compile(r"^(\d{4})(\s+(?:to|and|or)\s+)(\d{4})$")
NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|"
    "sixty|seventy|eighty|ninety|hundred|thousand|million|billion"
)
CALENDAR_WORDS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
)
NAMES_A_DATE = re.compile(rf"\d|\b(?:{NUMBER_WORDS}|{CALENDAR_WORDS})\b", re.IGNORECASE)


def _starts_sentence(text: str, position: int) -> bool:
    before = text[:position].rstrip(" \t\"'(\u201c")
    return not before or before[-1] in ".!?:\n"


def _article_end(text: str, start: int, end: int) -> int:
    """Length of a leading article that is not part of the name.

    A capitalised article inside a sentence ("in The New York Times") is part of the name.
    """
    found = ARTICLE.match(text[start:end])
    if not found:
        return 0
    if text[start].isupper() and not _starts_sentence(text, start):
        return 0
    return found.end()


def _without_final_period(text: str, start: int, end: int) -> int:
    """The end without a sentence-final period. Abbreviations keep theirs ("Inc.", "U.S.")."""
    if end - start < 2 or text[end - 1] != ".":
        return end
    last_word = text[start : end - 1].split()[-1] if text[start : end - 1].split() else ""
    if "." in last_word or last_word.rstrip(".").lower() in ABBREVIATIONS:
        return end
    return end - 1


def _trim(text: str, span: RawSpan) -> RawSpan:
    """Drop a leading article or approximator, a trailing possessive and a final period."""
    start, end = span.start, span.end
    changed = True
    while changed:
        changed = False
        skip = _article_end(text, start, end)
        if not skip and span.label in NUMERIC:
            found = APPROXIMATOR.match(text[start:end])
            skip = found.end() if found else 0
        if skip:
            start += skip
            changed = True
    end = _without_final_period(text, start, end)
    possessive = POSSESSIVE.search(text[start:end])
    if possessive:
        end -= len(possessive.group())
    return RawSpan(start=start, end=end, label=span.label)


def _split_year_range(text: str, span: RawSpan) -> list[RawSpan]:
    """ "1887 to 1889" is two dates, each useful on its own."""
    found = YEAR_RANGE.match(text[span.start : span.end]) if span.label == "DATE" else None
    if not found:
        return [span]
    second = span.start + found.start(3)
    return [
        RawSpan(start=span.start, end=span.start + 4, label="DATE"),
        RawSpan(start=second, end=second + 4, label="DATE"),
    ]


def _is_real(text: str, span: RawSpan) -> bool:
    value = text[span.start : span.end]
    if not value.strip() or value.lower() in {"the", "a", "an"}:
        return False
    return span.label != "DATE" or NAMES_A_DATE.search(value) is not None


def clean_spans(text: str, spans: Sequence[RawSpan]) -> list[RawSpan]:
    """Trim, split and filter the spans. Order is kept."""
    cleaned: list[RawSpan] = []
    for span in spans:
        trimmed = _trim(text, span)
        if trimmed.end <= trimmed.start:
            continue
        cleaned.extend(part for part in _split_year_range(text, trimmed) if _is_real(text, part))
    return cleaned
