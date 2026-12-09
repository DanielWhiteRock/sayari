"""Capitalised words nothing else found, offered as candidates for the LLM to decide.

In English a capitalised word inside a sentence is almost always a name. The small
statistical model misses many of them ("Instagram", "Jayesh Pagar"), so every run of
capitalised words that no other span covers is added as a `low` candidate of type MISC.
The classifier gives it a real category, or UNKNOWN when it is not an entity.

Left out, because capitals there say nothing: a single word that starts a sentence, heading
lines, runs of all-capital words, labels before a colon, calendar words and function words.
"""

# ruff: noqa: RUF001 - typographic quotes are matched on purpose

import re
from collections.abc import Sequence

from spacy.lang.en.stop_words import STOP_WORDS

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan

CANDIDATE_LABEL = "MISC"
WORD = re.compile(r"[^\W_]+(?:[.'’&-][^\W_]+)*")
POSSESSIVE = re.compile(r"['’]s$")
SENTENCE_END = ".!?:\n"
OPENERS = " \t\"'(“‘["
LINE_END = ".!?\"')”’"
MIN_MIXED_CASE_CHARS = 3
MAX_HEADING_WORDS = 8
GLUE = "_/@\\"  # a word touching one of these is part of a URL, a path or an identifier
NOT_NAMES = STOP_WORDS | frozenset(
    {
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "ok", "am", "pm", "tv", "id", "vs", "etc",
    }
)  # fmt: skip
# Ordinary words that often open a sentence right before a name ("Later O'Brien said").
OPENING_WORDS = frozenset(
    {
        "later", "meanwhile", "yesterday", "today", "tomorrow", "currently", "recently",
        "earlier", "former", "formerly", "finally", "initially", "eventually", "additionally",
        "furthermore", "similarly", "instead", "according", "following", "despite", "unlike",
        "like", "source", "sources", "note", "see", "read", "said", "says",
    }
)  # fmt: skip


def _is_name_word(word: str) -> bool:
    if not word[0].isupper() or word.lower() in NOT_NAMES:
        return False
    return len(word) >= MIN_MIXED_CASE_CHARS or (word.isupper() and len(word) > 1)


def _starts_sentence(text: str, start: int) -> bool:
    before = text[:start].rstrip(OPENERS)
    return not before or before[-1] in SENTENCE_END


def _heading_lines(text: str) -> list[tuple[int, int]]:
    """Character ranges of short lines that do not end like a sentence: titles and headings."""
    ranges = []
    position = 0
    for line in text.split("\n"):
        stripped = line.rstrip()
        short = len(stripped.split()) <= MAX_HEADING_WORDS
        if stripped and short and stripped[-1] not in LINE_END:
            ranges.append((position, position + len(line)))
        position += len(line) + 1
    return ranges


def _runs(text: str) -> list[list[re.Match[str]]]:
    """Runs of name words separated by single spaces."""
    runs: list[list[re.Match[str]]] = []
    previous_end = -2
    for word in WORD.finditer(text):
        glued = text[max(word.start() - 1, 0) : word.start()] + text[word.end() : word.end() + 1]
        if not _is_name_word(word.group()) or any(char in GLUE for char in glued):
            previous_end = -2
            continue
        if word.start() == previous_end + 1 and text[previous_end] == " ":
            runs[-1].append(word)
        else:
            runs.append([word])
        previous_end = word.end()
    return runs


def _without_opening_word(text: str, run: list[re.Match[str]]) -> list[re.Match[str]]:
    """Drop a first word that is capitalised only because it opens the sentence.

    It is an ordinary word if it is a known opener or also appears in lower case in the text.
    """
    first = run[0].group()
    if len(run) < 2 or first.isupper() or not _starts_sentence(text, run[0].start()):
        return run
    lower = first.lower()
    ordinary = lower in OPENING_WORDS or re.search(rf"\b{re.escape(lower)}\b", text) is not None
    return run[1:] if ordinary else run


def _is_candidate(text: str, run: list[re.Match[str]], opener_dropped: bool) -> bool:
    shouting = all(word.group().isupper() for word in run)
    if len(run) > 1:
        return not shouting
    if text[run[0].end() : run[0].end() + 1] == ":":
        return False  # a label: "ACTION: ..."
    return shouting or opener_dropped or not _starts_sentence(text, run[0].start())


def add_proper_nouns(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """The given spans plus a candidate for every uncovered run of capitalised words."""
    result = list(spans)
    headings = _heading_lines(text)
    for whole_run in _runs(text):
        run = _without_opening_word(text, whole_run)
        start = run[0].start()
        if any(low <= start < high for low, high in headings):
            continue
        if not _is_candidate(text, run, opener_dropped=len(run) < len(whole_run)):
            continue
        possessive = POSSESSIVE.search(run[-1].group())
        end = run[-1].end() - (len(possessive.group()) if possessive else 0)
        candidate = RawSpan(start=start, end=end, label=CANDIDATE_LABEL)
        if not any(candidate.overlaps(kept) for kept, _ in result):
            result.append((candidate, NlpConfidence.LOW))
    return sorted(result, key=lambda item: item[0].start)
