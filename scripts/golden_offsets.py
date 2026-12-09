"""Turn an ordered list of expected entities into entities with offsets in the document."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Annotation:
    text: str
    type: str
    alt_types: tuple[str, ...] = ()
    optional: bool = False


@dataclass(frozen=True)
class Located:
    annotation: Annotation
    char_start: int
    char_end: int = field(default=0)


def is_word_char(char: str) -> bool:
    return char.isalnum()


def stands_alone(text: str, start: int, end: int) -> bool:
    """True unless the match is inside a longer word or a hyphenated proper name."""
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    if is_word_char(before) or is_word_char(after):
        return False
    # "Tel Aviv" must not match the start of "Tel Aviv-Yafo"; "second" in "second-most" may.
    return not (after == "-" and end + 1 < len(text) and text[end + 1].isupper())


def locate(text: str, annotations: list[Annotation]) -> list[Located]:
    """Find each annotation after the previous one. Raises ValueError if one is not there."""
    position = 0
    located: list[Located] = []
    for item in annotations:
        start = text.find(item.text, position)
        while start >= 0 and not stands_alone(text, start, start + len(item.text)):
            start = text.find(item.text, start + 1)
        if start < 0:
            where = text[max(0, position - 40) : position]
            raise ValueError(f"{item.text!r} ({item.type}) not found after ...{where!r}")
        end = start + len(item.text)
        located.append(Located(item, start, end))
        position = end
    return located


def parse_annotation_file(content: str) -> list[Annotation]:
    """Lines of `text | TYPE | ALT,ALT | ?` (the last two parts may be missing)."""
    annotations = []
    for line in content.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")] + ["", ""]
        alts = tuple(alt for alt in parts[2].split(",") if alt)
        annotations.append(Annotation(parts[0], parts[1], alts, parts[3] == "?"))
    return annotations
