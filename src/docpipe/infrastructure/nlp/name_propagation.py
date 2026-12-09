"""Find a name everywhere in a document once it has been found anywhere in it.

A statistical model sees one sentence at a time: it finds "William King" where he is
introduced and misses "King" two sentences later. Within one document a name keeps its
meaning, so every other standalone occurrence of a found name, and of each word of a
person's name, is added with the same label. Added spans are `low`: the LLM decides.
"""

from collections import Counter
from collections.abc import Sequence

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan

NAMED = frozenset(
    {
        "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "EVENT", "PRODUCT", "WORK_OF_ART", "LAW",
        "LANGUAGE",
    }
)  # fmt: skip
MIN_CHARS = 3
GLUE = "-_/@"  # characters that join a word into an identifier, a path or a compound
# Words inside a person's name that are not themselves a name.
NOT_A_NAME = frozenset(
    {"the", "von", "van", "der", "del", "bin", "ibn", "lord", "lady", "sir", "dame", "saint",
     "pope", "junior", "senior"}
)  # fmt: skip


def _is_name(candidate: str) -> bool:
    return len(candidate) >= MIN_CHARS and candidate[0].isupper()


def _labels_by_name(text: str, spans: Sequence[Banded]) -> dict[str, str]:
    """Each name to spread and its label: whole names first, then the words of people's names."""
    whole: dict[str, Counter[str]] = {}
    parts: set[str] = set()
    for span, _ in spans:
        if span.label not in NAMED:
            continue
        name = text[span.start : span.end]
        if _is_name(name):
            whole.setdefault(name, Counter())[span.label] += 1
        words = name.split()
        if span.label == "PERSON" and len(words) > 1:
            parts.update(w for w in words if _is_name(w) and w.lower() not in NOT_A_NAME)
    labels = {name: counts.most_common(1)[0][0] for name, counts in whole.items()}
    for part in parts:
        labels.setdefault(part, "PERSON")
    return labels


def _stands_alone(text: str, start: int, end: int) -> bool:
    """Not inside a longer word or a hyphenated name ("Tel Aviv" in "Tel Aviv-Yafo")."""
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    if before.isalnum() or after.isalnum() or before in GLUE or after in GLUE[1:]:
        return False
    if after == "." and text[end + 1 : end + 2].isalnum():  # "Curie.org"
        return False
    return not (after == "-" and end + 1 < len(text) and text[end + 1].isupper())


def _inside_longer_name(text: str, start: int, end: int) -> bool:
    """True when a neighbouring word is capitalised: "Curie" in "the Curie Institute".

    A capitalised word before it does not count when that word only starts the sentence.
    """
    after = text[end:].lstrip(" ")
    if end < len(text) and text[end] == " " and after[:1].isupper():
        return True
    before = text[:start].rstrip(" ")
    if len(before) == start or not before:
        return False
    word_start = max(before.rfind(" "), before.rfind("\n")) + 1
    word = before[word_start:]
    if not word[:1].isupper() or not word[-1:].isalnum():
        return False
    lead = text[:word_start].rstrip(" \"'(\u201c")
    return bool(lead) and lead[-1] not in ".!?\n"


def _occurrences(text: str, name: str) -> list[int]:
    found = []
    start = text.find(name)
    while start >= 0:
        end = start + len(name)
        if _stands_alone(text, start, end) and not _inside_longer_name(text, start, end):
            found.append(start)
        start = text.find(name, start + 1)
    return found


def propagate_names(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """The given spans plus every uncovered occurrence of their names. Sorted by position."""
    result = list(spans)
    labels = _labels_by_name(text, spans)
    for name in sorted(labels, key=lambda item: (-len(item), item)):
        for start in _occurrences(text, name):
            added = RawSpan(start=start, end=start + len(name), label=labels[name])
            if not any(added.overlaps(kept) for kept, _ in result):
                result.append((added, NlpConfidence.LOW))
    return sorted(result, key=lambda item: item[0].start)
