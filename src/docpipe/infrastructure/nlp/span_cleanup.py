"""Tidy the statistical model's spans so that a token is the entity itself.

The model follows a newswire convention that keeps articles, possessives and
approximators inside a span ("the Curie Institute", "Tel Aviv's", "more than
30,000") and labels vague time words ("today") as dates. A stored token should
be the bare entity, so the same entity always has the same text."""

import re
from collections.abc import Sequence

from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.span_splitting import (
    split_at_open_parenthesis,
    split_at_spaced_dash,
    split_name_and_year,
    split_places,
    split_time_range,
    split_year_range,
)
from docpipe.infrastructure.nlp.span_trimming import (
    NUMBER_WORD,
    from_the_number,
    trim,
    without_footnote,
    without_label_word,
    without_lead_noun,
    without_quotes,
    without_role_title,
)

__all__ = ["clean_spans", "without_role_title"]

NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|"
    "sixty|seventy|eighty|ninety|hundred|thousand|million|billion"
)
CALENDAR_WORDS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
)
PERIOD = (
    "year|month|week|decade|century|quarter|summer|winter|spring|autumn|fall|season|weekend|day"
)
LEAD = "last|next|this|previous|following|past|coming"
# "last year", "the past few months"; a bare plural ("past months") names no period.
RELATIVE = rf"(?:{LEAD})\s+(?:(?:{PERIOD})\b|(?:few|several|couple of)\s+(?:{PERIOD})s)"
NAMES_A_DATE = re.compile(rf"\d|\b(?:{NUMBER_WORDS}|{CALENDAR_WORDS}|{RELATIVE})\b", re.IGNORECASE)
CAPITALISED = re.compile(r"\b[A-Z][a-z]+\b")
DATE_WORDS = frozenset(
    f"{CALENDAR_WORDS}|{PERIOD}|the|early|late|mid|new|eve|christmas|easter|thanksgiving|"
    "ramadan|passover|hanukkah|diwali|halloween|bc|ad|bce|ce|circa|around|about|since|until|"
    "from|between|in|on|by|of|to|and|or".split("|")
)
WEB_ADDRESS = re.compile(r"^(?:https?://\S+|www\.\S+|\S+\.[a-z]{2,}/\S*|\S+@\S+\.\S+)$", re.I)


def _is_real(text: str, span: RawSpan) -> bool:
    value = text[span.start : span.end]
    if not value.strip() or value.lower() in {"the", "a", "an"}:
        return False
    if WEB_ADDRESS.match(value):
        return False
    if span.label == "CARDINAL" and not NUMBER_WORD.search(value):
        return False
    if span.label == "DATE" and any(char.isdigit() for char in value):
        words = {word.lower() for word in CAPITALISED.findall(value)}
        if words - DATE_WORDS:
            return False  # "16, England 2-1": a name inside means the model misread it
    return span.label != "DATE" or NAMES_A_DATE.search(value) is not None


def clean_spans(text: str, spans: Sequence[RawSpan]) -> list[RawSpan]:
    """Trim, split and filter the spans. Order is kept."""
    cleaned: list[RawSpan] = []
    for span in spans:
        pieces = [
            part
            for dashed in split_at_spaced_dash(text, without_footnote(text, span))
            for part in split_at_open_parenthesis(text, dashed)
        ]
        for piece in pieces:
            bare = without_quotes(text, without_footnote(text, piece))
            named = without_lead_noun(text, trim(text, bare))
            trimmed = from_the_number(text, without_label_word(text, named))
            if trimmed.end > trimmed.start:
                parts = [
                    part
                    for years in split_year_range(text, trimmed)
                    for times in split_time_range(text, years)
                    for places in split_places(text, times)
                    for part in split_name_and_year(text, places)
                ]
                cleaned.extend(part for part in parts if _is_real(text, part))
    return cleaned
