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
from itertools import pairwise

from spacy.lang.en.stop_words import STOP_WORDS

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan
from docpipe.infrastructure.nlp.span_cleanup import without_role_title

CANDIDATE_LABEL = "MISC"
LOW = NlpConfidence.LOW
WORD = re.compile(r"[^\W_]+(?:[.'’&-][^\W_]+)*")
POSSESSIVE = re.compile(r"['’]s$")
SENTENCE_END = ".!?:\n"
OPENERS = " \t\"'(“‘["
LINE_END = ".!?\"')”’"
MIN_MIXED_CASE_CHARS = 3
MAX_HEADING_WORDS = 8
# Scripts without capital letters (Hebrew, Arabic, Indic, Thai, Japanese, Chinese, Korean):
# inside an English text such a word is a name given in its original spelling.
FOREIGN = r"[\u0590-\u06ff\u0900-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
OTHER_SCRIPT = re.compile(rf"{FOREIGN}{{2,}}(?: {FOREIGN}{{2,}})*")  # one name, all its words
# A headline directly above "By <Name>" is the title of the work that follows.
BYLINED_TITLE = re.compile(r"^([^\n]{5,150}[^\n.:;,\s])[ \t]*\n+By [A-Z]", re.MULTILINE)
INITIALS = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]")  # "U.S" of "U.S.", not "MLB.com"
CODE = re.compile(r"`[^`\n]+`")  # anything in back quotes is code, not prose
SERIAL = re.compile(r"[A-HJ-Z]|[IVX]{2,4}")  # "Type A", "World War II": only after a name word
CODE_NAME = re.compile(r"`([A-Za-z][\w.-]*)`")  # a name in back quotes: a tool, a library
# Numbers and dates are complete as found: a capitalised word beside them is something else.
NOT_EXTENDED = frozenset(
    {"DATE", "TIME", "MONEY", "PERCENT", "QUANTITY", "ORDINAL", "CARDINAL", "ADDRESS"}
)
# A nationality before a name describes it ("Israeli Mediterranean"): two entities.
NOT_MERGED = NOT_EXTENDED | {"NORP", "LANGUAGE"}
# "the C code", "a C++ compiler": a language named by one letter, known by the word after it.
ONE_LETTER_LANGUAGE = re.compile(
    r"(?<![\w.])([A-Z](?:\+\+|#)?) (?=(?:code|language|compiler|implementation|programs?|"
    r"librar(?:y|ies)|extensions?|source|bindings?|API)\b)"
)
GLUE = "_/@\\"  # a word touching one of these is part of a URL, a path or an identifier
# "non-HTTP", "anti-Nazi": a lower-case prefix and hyphen before a name are not part of it.
HYPHEN_PREFIX = re.compile(r"[a-z]+-(?=[^\W\d_a-z])")
NOT_NAMES = STOP_WORDS | frozenset(
    {
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "ok", "am", "pm", "tv", "id", "vs", "etc",
        "mp", "mps", "mep", "meps", "ceo", "cfo", "cto",  # a role after a name is not part of it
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
    code = [(found.start(), found.end()) for found in CODE.finditer(text)]
    previous_end = -2
    for found in WORD.finditer(text):
        prefix = HYPHEN_PREFIX.match(found.group())
        word = WORD.match(text, found.start() + prefix.end()) if prefix else found
        if word is None:
            continue
        glued = text[max(word.start() - 1, 0) : word.start()] + text[word.end() : word.end() + 1]
        follows = word.start() == previous_end + 1 and text[previous_end] == " "
        named = _is_name_word(word.group()) or (follows and SERIAL.fullmatch(word.group()))
        in_code = any(low <= word.start() < high for low, high in code)
        if not named or in_code or any(char in GLUE for char in glued):
            previous_end = -2
            continue
        if follows:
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


def _is_partial_name(item: Banded, start: int, end: int) -> bool:
    """An uncertain named span lying inside a longer run of capitalised words."""
    span, band = item
    named = span.label not in NOT_EXTENDED
    inside = start <= span.start and span.end <= end and span.length < end - start
    return band is LOW and named and inside


def _are_one_name(text: str, inside: list[Banded], start: int, end: int) -> bool:
    """Uncertain names that follow each other with one space and fill a whole run."""
    ordered = sorted(inside, key=lambda item: item[0].start)
    spans = [span for span, _ in ordered]
    if len(spans) < 2 or spans[0].start != start or spans[-1].end != end:
        return False
    unmergeable = NOT_MERGED | {CANDIDATE_LABEL}  # a candidate beside names is its own name
    if any(band is not LOW or span.label in unmergeable for span, band in ordered):
        return False
    return all(text[a.end : b.start] == " " for a, b in pairwise(spans))


def _is_candidate(text: str, run: list[re.Match[str]], opener_dropped: bool) -> bool:
    shouting = all(word.group().isupper() for word in run)
    if len(run) > 1:
        return not shouting
    if text[run[0].end() : run[0].end() + 1] == ":":
        return False  # a label: "ACTION: ..."
    return shouting or opener_dropped or not _starts_sentence(text, run[0].start())


def _uncovered_groups(
    run: list[re.Match[str]], covering: Sequence[RawSpan]
) -> list[list[re.Match[str]]]:
    """The words of a run that no span covers, as groups of neighbours."""
    groups: list[list[re.Match[str]]] = [[]]
    for word in run:
        if any(span.start < word.end() and word.start() < span.end for span in covering):
            groups.append([])
        else:
            groups[-1].append(word)
    return [group for group in groups if group]


def _is_first_name(run: list[re.Match[str]], found: RawSpan) -> bool:
    """A sentence-opening word before a lone surname the model found ("Isabel Moreno").

    When the model found a longer name ("Contact Laura Bianchi"), it left the opener out.
    """
    return len(run) == 2 and (found.start, found.end) == run[1].span()


def _span_of(words: list[re.Match[str]], label: str) -> RawSpan:
    possessive = POSSESSIVE.search(words[-1].group())
    end = words[-1].end() - (len(possessive.group()) if possessive else 0)
    text = words[-1].string
    if INITIALS.fullmatch(words[-1].group()) and text[end : end + 1] == ".":
        end += 1  # "U.S." keeps the period of its last letter
    return RawSpan(start=words[0].start(), end=end, label=label)


def add_proper_nouns(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """The given spans plus a candidate for every uncovered run of capitalised words.

    A run that contains exactly one uncertain name ("Ashish" in "Ashish Vaswani") was found
    in part: that span grows to the whole run and keeps its label.
    """
    result = list(spans)
    headings = _heading_lines(text)
    for whole_run in _runs(text):
        run = _without_opening_word(text, whole_run)
        start, end = run[0].start(), run[-1].end()
        if any(low <= start < high for low, high in headings):
            continue
        if not _is_candidate(text, run, opener_dropped=len(run) < len(whole_run)):
            continue
        inside = [item for item in result if item[0].start < end and start < item[0].end]
        if not inside:
            result.append((_span_of(run, CANDIDATE_LABEL), LOW))
        elif len(inside) == 1 and _is_partial_name(inside[0], start, end):
            found = inside[0][0]
            opens = _starts_sentence(text, start) and found.start > start
            grown = _span_of(
                run[1:] if opens and not _is_first_name(run, found) else run, found.label
            )
            result.remove(inside[0])
            result.append((without_role_title(text, grown), LOW))
        elif _are_one_name(text, inside, start, end):
            for item in inside:
                result.remove(item)
            result.append((RawSpan(start=start, end=end, label=inside[-1][0].label), LOW))
        else:
            for group in _uncovered_groups(run, [span for span, _ in inside]):
                result.append((_span_of(group, CANDIDATE_LABEL), LOW))
    extra = [(q.start(1), q.end(1)) for q in CODE_NAME.finditer(text)]
    extra += [(word.start(), word.end()) for word in OTHER_SCRIPT.finditer(text)]
    extra += [(name.start(1), name.end(1)) for name in ONE_LETTER_LANGUAGE.finditer(text)]
    for low, high in extra:
        candidate = RawSpan(start=low, end=high, label=CANDIDATE_LABEL)
        if not any(candidate.overlaps(kept) for kept, _ in result):
            result.append((candidate, LOW))
    for headline in BYLINED_TITLE.finditer(text):
        title = RawSpan(start=headline.start(1), end=headline.end(1), label="WORK_OF_ART")
        if any(title.overlaps(span) and band is not LOW for span, band in result):
            continue  # a span a rule is certain of is never covered
        result = [item for item in result if not (title.overlaps(item[0]) and item[1] is LOW)]
        result.append((title, LOW))
    return sorted(result, key=lambda item: item[0].start)
