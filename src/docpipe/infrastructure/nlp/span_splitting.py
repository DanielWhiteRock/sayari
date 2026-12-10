"""Split a span that holds two entities: a range, a place pair, a name and its year."""

import re

from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.span_trimming import NAMED

PLACES = frozenset({"GPE", "LOC", "FAC"})
# Not "Washington, D.C.": an abbreviation after the comma belongs to the name.
PLACE_PAIR = re.compile(r"^([^\W\d_a-z][^,]*), ([^\W\d_a-z](?![.A-Z])[^,]*)$")
NAME_OF_YEAR = re.compile(r"^(.+\S) (?:of|in) (?:the )?(\d{4}s?)$")
YEAR_RANGE = re.compile(r"^(\d{4})(\s+(?:to|and|or)\s+)(\d{4})$")
CLOCK = r"\d{1,2}(?::\d{2}\s*(?:[ap]\.?m\.?)?|\s*[ap]\.?m\.?)"  # needs a colon or am/pm
TIME_RANGE = re.compile(rf"^({CLOCK})\s+(?:to|until|and)\s+({CLOCK}(?:\s.*)?)$", re.IGNORECASE)
# A line break, a spaced dash, a dash typed as two or three hyphens, or a back quote.
# "Mayor of Greater Manchester Andy Burnham": after "<office> of" come a place and the person
# who holds the office. The person is the last two words; the classifier labels both.
OFFICE_OF = re.compile(
    r"\b(?:Mayor|Governor|President|Premier|Prime Minister|First Minister|Minister|Secretary|"
    r"Chancellor|Leader|Chairman|Chair|Director|Head|Bishop|Archbishop|Chief Executive)"
    r"\s+of\s+(?:the\s+)?$"
)
# An office is also held at an institution ("Director of the ... Fund"): never split those.
INSTITUTION = re.compile(
    r"\b(?:Fund|Bank|Party|University|College|Institute|Department|Ministry|Agency|Office|"
    r"Service|Council|Committee|Commission|Board|Authority|Association|Society|Foundation|"
    r"Company|Corporation|Group|Trust|Bureau|Court|Church|Museum|Center|Centre|School)\b"
)
PLACE_THEN_PERSON = re.compile(r"^(\S+(?: \S+)*?) ([A-Z][a-z]+ [A-Z][a-z'-]+)$")
SEPARATOR = re.compile(r"\s*\n\s*|\s+[\u2014\u2013]\s+|\s*-{2,3}\s*|`")


def split_year_range(text: str, span: RawSpan) -> list[RawSpan]:
    """ "1887 to 1889" is two dates, each useful on its own."""
    found = YEAR_RANGE.match(text[span.start : span.end]) if span.label == "DATE" else None
    if not found:
        return [span]
    second = span.start + found.start(3)
    return [
        RawSpan(start=span.start, end=span.start + 4, label="DATE"),
        RawSpan(start=second, end=second + 4, label="DATE"),
    ]


def split_time_range(text: str, span: RawSpan) -> list[RawSpan]:
    """ "2:00 p.m. to 4:00 p.m." is two times of day."""
    found = TIME_RANGE.match(text[span.start : span.end]) if span.label == "TIME" else None
    if not found:
        return [span]
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label="TIME"),
        RawSpan(start=span.start + found.start(2), end=span.end, label="TIME"),
    ]


def split_name_and_year(text: str, span: RawSpan) -> list[RawSpan]:
    """ "Meiji Restoration of 1868" is the event and its year."""
    found = NAME_OF_YEAR.match(text[span.start : span.end]) if span.label in NAMED else None
    if not found:
        return [span]
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label=span.label),
        RawSpan(start=span.start + found.start(2), end=span.end, label="DATE"),
    ]


def split_places(text: str, span: RawSpan) -> list[RawSpan]:
    """ "Henoko Bay, Nago" is a place and the town it lies in: two places."""
    found = PLACE_PAIR.match(text[span.start : span.end]) if span.label in PLACES else None
    if not found:
        return [span]
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label=span.label),
        RawSpan(start=span.start + found.start(2), end=span.end, label=span.label),
    ]


def split_at_open_parenthesis(text: str, span: RawSpan) -> list[RawSpan]:
    """A span holding half of a pair of parentheses is two things ("Tagus (Tejo")."""
    value = text[span.start : span.end]
    if value.count("(") == value.count(")"):
        return [span]
    cut = span.start + max(value.find("("), value.find(")"))
    found = []
    for low, high in ((span.start, cut), (cut + 1, span.end)):
        value = text[low:high]
        if value.strip():
            low += len(value) - len(value.lstrip())
            found.append(RawSpan(start=low, end=low + len(value.strip()), label=span.label))
    return found


def split_at_spaced_dash(text: str, span: RawSpan) -> list[RawSpan]:
    """A dash with spaces around it separates two things ("Contract \u2014 Sports Illustrated")."""
    pieces = []
    start = span.start
    for dash in SEPARATOR.finditer(text, span.start, span.end):
        if dash.start() > start:
            pieces.append(RawSpan(start=start, end=dash.start(), label=span.label))
        start = dash.end()
    if span.end > start:
        pieces.append(RawSpan(start=start, end=span.end, label=span.label))
    return pieces


def split_office_holder(text: str, span: RawSpan) -> list[RawSpan]:
    """ "Greater Manchester Andy Burnham" after "Mayor of" is a place and a person."""
    if span.label not in NAMED or not OFFICE_OF.search(text, 0, span.start):
        return [span]
    if INSTITUTION.search(text, span.start, span.end):
        return [span]
    found = PLACE_THEN_PERSON.match(text[span.start : span.end])
    if not found or not all(word[0].isupper() for word in found.group(1).split()):
        return [span]
    person = span.start + found.start(2)
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label="GPE"),
        RawSpan(start=person, end=span.end, label="PERSON"),
    ]
