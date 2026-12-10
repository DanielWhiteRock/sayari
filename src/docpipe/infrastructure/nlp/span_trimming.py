"""Trim a span to the entity itself: no article, title, footnote mark, quote or lead word."""

import re

from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.name_joining import LABEL_WORDS

NUMERIC = frozenset({"CARDINAL", "MONEY", "PERCENT", "QUANTITY", "DATE", "TIME"})
ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
A_NUMBER = re.compile(
    r"^an?\s+(?:hundred|thousand|million|billion|trillion|dozen)\b", re.IGNORECASE
)
POSSESSIVE = re.compile(r"['’]s$")  # noqa: RUF001
APPROXIMATOR = re.compile(
    r"^(?:more than|less than|fewer than|at least|at most|up to|as many as|as much as|"
    r"no later than|not later than|no earlier than|as of|as early as|as late as|prior to|"
    r"between|from|over|under|about|around|roughly|nearly|almost|approximately|some|early|late|mid|"
    r"only|just|"
    r"age|aged|ages)\s+",
    re.IGNORECASE,
)
# Courtesy and role titles are not part of a person's name ("Mr. Fogg" is Fogg). Styles a
# person is always named with stay ("Lord Byron", "Pope Leo XIV").
ROLE_TITLE = re.compile(
    r"^(?:Mr|Mrs|Ms|Miss|Dr|Prof|Professor|President|Commander|Cmdr|Commodore|Corporal|Private|"
    r"Brigadier|Marshal|Sheriff|Constable|Superintendent|Ambassador|Consul|Bishop|Rabbi|Imam|"
    r"Father|Sister|Brother|Sir|Dame|Senator|Sen|Governor|Gov|Judge|Justice|"
    r"Captain|Capt|Colonel|Col|General|Gen|Admiral|Minister|Chancellor|Mayor|Chairman|Coach|"
    r"Sergeant|Sgt|Lieutenant|Lt|Major|Reverend|Rev|Secretary|Representative|Rep|Director|"
    r"Officer|Detective|Inspector|Prime Minister|Vice President|Chief Executive(?: Officer)?|"
    r"Chief Justice|Attorney General|Secretary General|First Minister|Foreign Minister|"
    r"Finance Minister|Deputy Prime Minister|CEO)\.?\s+(?=[^\W\d_a-z])"  # any capital
)
# A reStructuredText role before a number (":pep:`257`") is markup, not part of it.
MARKUP_ROLE = re.compile(r"^:?[A-Za-z][\w-]*:`")
FOOTNOTE = re.compile(r"[.,;:]?\[\w{0,4}\]?$|\s+&(?:amp;?)?$")  # or a dangling ampersand
LABELLED_NUMBER = re.compile(r"^([A-Za-z]+)\.? (\d[\d-]*)$")
QUOTES = "'\"\u2018\u2019\u201c\u201d"
CLOSING_QUOTE = re.compile(rf"[{QUOTES}](?:\s|$)")
TRAILING_ROLE = re.compile(r"\s+(?:MPs?|CEO|CFO|CTO|MEPs?)$")
ABBREVIATIONS = frozenset(
    {
        "inc", "corp", "co", "ltd", "llc", "plc", "gmbh", "bros", "jr", "sr", "dr", "mr", "mrs",
        "ms", "prof", "st", "ave", "blvd", "rd", "mt", "ft", "no", "vs", "etc", "jan", "feb",
        "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "am", "pm",
    }
)  # fmt: skip
LEAD_WORDS = re.compile(r"^(?:[a-z]+\s+)+(?=[$\u20ac\u00a3]?\d)")
NAMED = frozenset({"PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "EVENT", "PRODUCT", "LAW"})
# Lower-case words that belong to a name ("de Gaulle", "van der Waals", "Bank of England").
PARTICLES = frozenset(
    {"de", "del", "della", "der", "den", "di", "da", "du", "la", "le", "van", "von", "bin",
     "ibn", "al", "el", "ter", "ten", "dos", "das", "y", "of", "the", "and", "for"}
)  # fmt: skip
NUMBER_WORD = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|\w+ty|"
    r"hundreds?|thousands?|millions?|billions?|trillions?|dozens?|half|zero|once|twice)\b",
    re.IGNORECASE,
)


def _starts_sentence(text: str, position: int) -> bool:
    before = text[:position].rstrip(" \t\"'(\u201c")
    return not before or before[-1] in ".!?:\n"


def _article_end(text: str, start: int, end: int) -> int:
    """Length of a leading article that is not part of the name.

    A capitalised article inside a sentence ("in The New York Times") is part of the name.
    """
    found = ARTICLE.match(text[start:end])
    if not found or A_NUMBER.match(text[start:end]):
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


def without_role_title(text: str, span: RawSpan) -> RawSpan:
    """A person's span without a leading courtesy or role title."""
    if span.label != "PERSON":
        return span
    start = span.start
    while found := ROLE_TITLE.match(text[start : span.end]):  # "Lieutenant Colonel Jane Doe"
        start += found.end()
    return span if start == span.start else RawSpan(start=start, end=span.end, label=span.label)


def without_footnote(text: str, span: RawSpan) -> RawSpan:
    """A span without a footnote marker stuck to its end ("Mather,[11]")."""
    found = FOOTNOTE.search(text[span.start : span.end])
    if not found or found.start() == 0:
        return span
    return RawSpan(start=span.start, end=span.start + found.start(), label=span.label)


def trim(text: str, span: RawSpan) -> RawSpan:
    """Drop a leading article or approximator, a trailing possessive and a final period."""
    start, end = span.start, span.end
    changed = True
    while changed:
        changed = False
        skip = _article_end(text, start, end)
        if not skip and span.label in NUMERIC:
            found = APPROXIMATOR.match(text[start:end]) or MARKUP_ROLE.match(text[start:end])
            skip = found.end() if found else 0
        if skip:
            start += skip
            changed = True
    end = _without_final_period(text, start, end)
    possessive = POSSESSIVE.search(text[start:end])
    if possessive:
        end -= len(possessive.group())
    if end <= start:
        return span
    role = TRAILING_ROLE.search(text[start:end]) if span.label in NAMED else None
    if role:
        end -= len(role.group())
    return without_role_title(text, RawSpan(start=start, end=end, label=span.label))


def without_label_word(text: str, span: RawSpan) -> RawSpan:
    """ "Invoice 48213" taken for a name is the number 48213. A legal reference is kept."""
    found = LABELLED_NUMBER.match(text[span.start : span.end])
    if not found or span.label not in NAMED - {"LAW"}:
        return span
    if found.group(1).lower() not in LABEL_WORDS:
        return span
    return RawSpan(start=span.start + found.start(2), end=span.end, label="CARDINAL")


def from_the_number(text: str, span: RawSpan) -> RawSpan:
    """ "record 1.5 billion" starts at the number; "twenty units" is left alone."""
    found = LEAD_WORDS.match(text[span.start : span.end])
    if not found or span.label not in NUMERIC - {"DATE", "TIME"}:
        return span
    if NUMBER_WORD.search(found.group()):
        return span
    return RawSpan(start=span.start + found.end(), end=span.end, label=span.label)


def without_quotes(text: str, span: RawSpan) -> RawSpan:
    """A number or date without the quotation marks around it, or anything after them."""
    if span.label not in NUMERIC:
        return span
    value = text[span.start : span.end]
    start = span.start + len(value) - len(value.lstrip(QUOTES))
    closing = CLOSING_QUOTE.search(text, start, span.end)
    end = closing.start() if closing else span.end
    return span if end <= start else RawSpan(start=start, end=end, label=span.label)


def without_lead_noun(text: str, span: RawSpan) -> RawSpan:
    """A name without ordinary lower-case words before it ("river Tagus", "poet Lord Byron")."""
    if span.label not in NAMED:
        return span
    start = span.start
    while True:
        words = text[start : span.end].split(None, 1)
        first = words[0] if words else ""
        rest = words[1] if len(words) > 1 else ""
        # A particle is kept at the start of a name ("de Gaulle"), not after a dropped
        # word ("poet and painter Blake").
        particle = first in PARTICLES and start == span.start
        ordinary = first.isalpha() and first.islower() and not particle
        if not (ordinary and any(char.isupper() for char in rest)):
            break
        start = span.end - len(rest)
    return span if start == span.start else RawSpan(start=start, end=span.end, label=span.label)
