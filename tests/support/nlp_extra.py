# ruff: noqa: RUF001
"""Generated documents and spans for property-style tests of the NLP post-processing.

Everything is derived from a seeded `random.Random`, so a failing case is the same on
every run. Spans always start and end at word boundaries, as spaCy's spans do.
"""

import itertools
import random
import re
from collections.abc import Iterable, Sequence

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan

LOW, HIGH, REVIEW = NlpConfidence.LOW, NlpConfidence.HIGH, NlpConfidence.REVIEW
# Phrases of the kinds the post-processing has rules for: names, titles, numbers with
# units, ranges, possessives, other scripts, code, addresses of web pages, headings.
FRAGMENTS = [
    "Marie Curie", "Curie", "the Curie Institute", "Tel Aviv", "Tel Aviv-Yafo", "Acme Corp",
    "Section 5", "Apollo 11", "Boeing 747", "12,248 sq mi", "5 km", "22–23%", "10-15%",
    "$5 million", "1887 to 1889", "2:00 p.m. to 4:00 p.m.", "Mr. Fogg",
    "President Nelson Mandela", "Zoë Müller", "São Paulo", "京都", "`pip`",
    "O'Brien", "AT&T", "Bank of the Northern Rivers", "City of London", "more than 30,000",
    "the 1990s", "last year", "today", "Toyota's", "(Tejo)", "—", "--", "and", "of the",
    "said", "in", "met", "paid", "was", "\n\n", "By Tom Brown", "Henoko Bay, Nago",
    "Great Depression of the 1930s", "Invoice 48213", "7", "0091", "twenty", "3 times",
    "World War II", "https://example.org/a_b", "x@Corp.com", "\U0001f389", "Later", "The", "A",
    "It",
]  # fmt: skip
SEPARATORS = [". ", "; ", ", ", " ", " ", " ", "! ", "? ", ": ", ".\n"]
LABELS = [
    "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "EVENT", "PRODUCT", "WORK_OF_ART", "LAW",
    "DATE", "TIME", "MONEY", "PERCENT", "QUANTITY", "CARDINAL", "MISC", "ADDRESS", "ORDINAL",
]  # fmt: skip
BANDS = [LOW, LOW, LOW, HIGH, REVIEW]
WORD = re.compile(r"\S+")
Document = tuple[str, list[Banded]]


def span_over(text: str, piece: str, label: str, occurrence: int = 0) -> RawSpan:
    """A span over the given occurrence (0 is the first) of `piece` in `text`."""
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(piece, start + 1)
    return RawSpan(start=start, end=start + len(piece), label=label)


def labelled(text: str, spans: Iterable[RawSpan]) -> list[tuple[str, str]]:
    return [(text[span.start : span.end], span.label) for span in spans]


def banded(text: str, piece: str, label: str, band: NlpConfidence = LOW) -> Banded:
    """A span over the first occurrence of `piece` in `text`."""
    start = text.index(piece)
    return RawSpan(start=start, end=start + len(piece), label=label), band


def shown(text: str, items: Iterable[Banded]) -> list[tuple[str, str, str]]:
    """Spans as (text, label, band), which is what a failing assertion should print."""
    return [(text[span.start : span.end], span.label, band.value) for span, band in items]


def document(rng: random.Random, run_on: bool = True) -> Document:
    """A text of random fragments with non-overlapping, word-aligned spans on some of them.

    Most spans cover a fragment or some of its words. Some fragments carry two spans side
    by side (a name found in two pieces), and some spans run on over the separator into the
    next fragment, as a model's span does when it misreads a dash or a line break.
    """
    pieces: list[str] = []
    ranges: list[tuple[int, int]] = []
    position = 0
    for _ in range(rng.randint(1, 14)):
        fragment = rng.choice(FRAGMENTS)
        ranges.append((position, position + len(fragment)))
        separator = rng.choice(SEPARATORS)
        pieces += [fragment, separator]
        position += len(fragment) + len(separator)
    text = "".join(pieces)
    spans: list[Banded] = []
    covered = 0

    def add(start: int, end: int) -> None:
        spans.append((RawSpan(start=start, end=end, label=rng.choice(LABELS)), rng.choice(BANDS)))

    for index, (low, high) in enumerate(ranges):
        words = list(WORD.finditer(text, max(low, covered), high))
        choice = rng.random()
        if not words or choice > 0.55:
            continue
        beyond = (
            list(WORD.finditer(text, high, ranges[index + 1][1])) if index + 1 < len(ranges) else []
        )
        if choice < 0.08 and beyond and run_on:
            covered = beyond[-1].end()
            add(words[0].start(), covered)
        elif choice < 0.22 and len(words) > 1:
            cut = rng.randrange(1, len(words))
            add(words[0].start(), words[cut - 1].end())
            add(words[cut].start(), words[-1].end())
        elif choice < 0.38:
            first = rng.randrange(len(words))
            add(words[first].start(), words[rng.randrange(first, len(words))].end())
        else:
            add(words[0].start(), words[-1].end())
    return text, spans


def documents(seed: int, count: int, run_on: bool = True) -> list[Document]:
    """`count` documents. With `run_on=False` no span reaches into the next fragment."""
    rng = random.Random(seed)
    return [document(rng, run_on) for _ in range(count)]


def lie_inside(text: str, spans: Iterable[RawSpan]) -> bool:
    return all(0 <= span.start < span.end <= len(text) for span in spans)


def overlapping(spans: Sequence[RawSpan]) -> list[tuple[RawSpan, RawSpan]]:
    """Every pair of neighbours (by position) that share a character."""
    ordered = sorted(spans, key=lambda span: (span.start, span.end))
    return [(a, b) for a, b in itertools.pairwise(ordered) if a.end > b.start]


def in_order(spans: Sequence[RawSpan]) -> bool:
    return [span.start for span in spans] == sorted(span.start for span in spans)
