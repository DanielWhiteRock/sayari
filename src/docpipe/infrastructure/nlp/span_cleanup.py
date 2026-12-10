"""Tidy the statistical model's spans so that a token is the entity itself.

The model follows a newswire convention that keeps articles, possessives and
approximators inside a span ("the Curie Institute", "Tel Aviv's", "more than
30,000") and labels vague time words ("today") as dates. A stored token should
be the bare entity, so the same entity always has the same text.
"""

import re
from collections.abc import Sequence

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
    r"over|under|about|around|roughly|nearly|almost|approximately|some|early|late|mid|"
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
    r"Finance Minister|Deputy Prime Minister|CEO)\.?\s+(?=[A-Z])"
)
FOOTNOTE = re.compile(r"[.,;:]?\[\w{0,4}\]?$|\s+&(?:amp;?)?$")  # or a dangling ampersand
PLACES = frozenset({"GPE", "LOC", "FAC"})
# Not "Washington, D.C.": an abbreviation after the comma belongs to the name.
PLACE_PAIR = re.compile(r"^([A-Z][^,]*), ([A-Z](?![.A-Z])[^,]*)$")
NAME_OF_YEAR = re.compile(r"^(.+\S) (?:of|in) (?:the )?(\d{4}s?)$")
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
LEAD_WORDS = re.compile(r"^(?:[a-z]+\s+)+(?=[$\u20ac\u00a3]?\d)")
NAMED = frozenset({"PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "EVENT", "PRODUCT", "LAW"})
# Lower-case words that belong to a name ("de Gaulle", "van der Waals", "Bank of England").
PARTICLES = frozenset(
    {"de", "del", "della", "der", "den", "di", "da", "du", "la", "le", "van", "von", "bin",
     "ibn", "al", "el", "ter", "ten", "dos", "das", "y", "of", "the", "and", "for"}
)  # fmt: skip
CLOCK = r"\d{1,2}(?::\d{2}\s*(?:[ap]\.?m\.?)?|\s*[ap]\.?m\.?)"  # needs a colon or am/pm
TIME_RANGE = re.compile(rf"^({CLOCK})\s+(?:to|until|and)\s+({CLOCK}(?:\s.*)?)$", re.IGNORECASE)
WEB_ADDRESS = re.compile(r"^(?:https?://\S+|www\.\S+|\S+\.[a-z]{2,}/\S*|\S+@\S+\.\S+)$", re.I)
# A line break, a spaced dash, a dash typed as two or three hyphens, or a back quote.
SEPARATOR = re.compile(r"\s*\n\s*|\s+[\u2014\u2013]\s+|\s*-{2,3}\s*|`")
NUMBER_WORD = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|\w+ty|"
    r"hundreds?|thousands?|millions?|billions?|trillions?|dozens?|half|zero|once|twice)\b",
    re.IGNORECASE,
)
SPACED_DASH = re.compile(r"\s+[\u2014\u2013]\s+")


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
    found = ROLE_TITLE.match(text[span.start : span.end])
    return (
        span
        if not found
        else RawSpan(start=span.start + found.end(), end=span.end, label=span.label)
    )


def _without_footnote(text: str, span: RawSpan) -> RawSpan:
    """A span without a footnote marker stuck to its end ("Mather,[11]")."""
    found = FOOTNOTE.search(text[span.start : span.end])
    if not found or found.start() == 0:
        return span
    return RawSpan(start=span.start, end=span.start + found.start(), label=span.label)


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
    if end <= start:
        return span
    role = TRAILING_ROLE.search(text[start:end]) if span.label in NAMED else None
    if role:
        end -= len(role.group())
    return without_role_title(text, RawSpan(start=start, end=end, label=span.label))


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


def _split_time_range(text: str, span: RawSpan) -> list[RawSpan]:
    """ "2:00 p.m. to 4:00 p.m." is two times of day."""
    found = TIME_RANGE.match(text[span.start : span.end]) if span.label == "TIME" else None
    if not found:
        return [span]
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label="TIME"),
        RawSpan(start=span.start + found.start(2), end=span.end, label="TIME"),
    ]


def _split_name_and_year(text: str, span: RawSpan) -> list[RawSpan]:
    """ "Meiji Restoration of 1868" is the event and its year."""
    found = NAME_OF_YEAR.match(text[span.start : span.end]) if span.label in NAMED else None
    if not found:
        return [span]
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label=span.label),
        RawSpan(start=span.start + found.start(2), end=span.end, label="DATE"),
    ]


def _without_label_word(text: str, span: RawSpan) -> RawSpan:
    """ "Invoice 48213" taken for a name is the number 48213. A legal reference is kept."""
    found = LABELLED_NUMBER.match(text[span.start : span.end])
    if not found or span.label not in NAMED - {"LAW"}:
        return span
    if found.group(1).lower() not in LABEL_WORDS:
        return span
    return RawSpan(start=span.start + found.start(2), end=span.end, label="CARDINAL")


def _from_the_number(text: str, span: RawSpan) -> RawSpan:
    """ "record 1.5 billion" starts at the number; "twenty units" is left alone."""
    found = LEAD_WORDS.match(text[span.start : span.end])
    if not found or span.label not in NUMERIC - {"DATE", "TIME"}:
        return span
    if NUMBER_WORD.search(found.group()):
        return span
    return RawSpan(start=span.start + found.end(), end=span.end, label=span.label)


def _without_quotes(text: str, span: RawSpan) -> RawSpan:
    """A number or date without the quotation marks around it, or anything after them."""
    if span.label not in NUMERIC:
        return span
    value = text[span.start : span.end]
    start = span.start + len(value) - len(value.lstrip(QUOTES))
    closing = CLOSING_QUOTE.search(text, start, span.end)
    end = closing.start() if closing else span.end
    return span if end <= start else RawSpan(start=start, end=end, label=span.label)


def _split_places(text: str, span: RawSpan) -> list[RawSpan]:
    """ "Henoko Bay, Nago" is a place and the town it lies in: two places."""
    found = PLACE_PAIR.match(text[span.start : span.end]) if span.label in PLACES else None
    if not found:
        return [span]
    return [
        RawSpan(start=span.start, end=span.start + found.end(1), label=span.label),
        RawSpan(start=span.start + found.start(2), end=span.end, label=span.label),
    ]


def _split_at_open_parenthesis(text: str, span: RawSpan) -> list[RawSpan]:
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


def _without_lead_noun(text: str, span: RawSpan) -> RawSpan:
    """A name without ordinary lower-case words before it ("river Tagus", "poet Lord Byron")."""
    if span.label not in NAMED:
        return span
    start = span.start
    while True:
        words = text[start : span.end].split(None, 1)
        first = words[0] if words else ""
        rest = words[1] if len(words) > 1 else ""
        ordinary = first.isalpha() and first.islower() and first not in PARTICLES
        if not (ordinary and any(char.isupper() for char in rest)):
            break
        start = span.end - len(rest)
    return span if start == span.start else RawSpan(start=start, end=span.end, label=span.label)


def _split_at_spaced_dash(text: str, span: RawSpan) -> list[RawSpan]:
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
            for dashed in _split_at_spaced_dash(text, _without_footnote(text, span))
            for part in _split_at_open_parenthesis(text, dashed)
        ]
        for piece in pieces:
            bare = _without_quotes(text, _without_footnote(text, piece))
            named = _without_lead_noun(text, _trim(text, bare))
            trimmed = _from_the_number(text, _without_label_word(text, named))
            if trimmed.end > trimmed.start:
                parts = [
                    part
                    for years in _split_year_range(text, trimmed)
                    for times in _split_time_range(text, years)
                    for places in _split_places(text, times)
                    for part in _split_name_and_year(text, places)
                ]
                cleaned.extend(part for part in parts if _is_real(text, part))
    return cleaned
