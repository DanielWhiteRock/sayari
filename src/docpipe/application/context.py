"""Cut the context of a token out of the source text by its offsets."""

import re

from docpipe.domain.enums import ContextScope

BLOCK_BREAK = re.compile(r"\f|\n\s*\n")
SENTENCE_BREAK = re.compile(r"[.!?]\s+")
SENTENCE_END = re.compile(r"[.!?](?=\s|\Z)")

Span = tuple[int, int]


def paragraph_spans(text: str) -> list[Span]:
    """Start and end of every non-empty paragraph, in order."""
    spans: list[Span] = []
    cursor = 0
    for match in BLOCK_BREAK.finditer(text):
        if match.start() > cursor:
            spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return spans or [(0, len(text))]


def index_at(spans: list[Span], position: int) -> int:
    """Index of the last paragraph starting at or before position."""
    index = 0
    for candidate, (start, _) in enumerate(spans):
        if start <= position:
            index = candidate
    return index


def block_span(text: str, start: int, end: int, neighbours: int) -> Span:
    """The paragraph(s) around a token, widened by a number of neighbours each side."""
    spans = paragraph_spans(text)
    first = max(index_at(spans, start) - neighbours, 0)
    last = min(index_at(spans, end - 1) + neighbours, len(spans) - 1)
    return min(spans[first][0], start), max(spans[last][1], end)


def sentence_span(text: str, start: int, end: int) -> Span:
    """The sentence around a token, never crossing its paragraph."""
    left, right = block_span(text, start, end, neighbours=0)
    for match in SENTENCE_BREAK.finditer(text, left, start):
        if match.end() <= start:
            left = match.end()
    closing = SENTENCE_END.search(text, max(end - 1, start), right)
    return left, closing.end() if closing else right


def window(text: str, span: Span, start: int, end: int, cap: int) -> str:
    """The span's text, narrowed to cap characters around the token when too long."""
    left, right = span
    if right - left <= cap:
        return text[left:right].strip()
    if end - start >= cap:
        return text[start:end]
    centred = start - (cap - (end - start)) // 2
    begin = max(left, min(centred, right - cap))
    return text[begin : begin + cap].strip()


class OffsetContextBuilder:
    """Builds sentence, paragraph or section context for a token."""

    def __init__(self, max_sentence_chars: int, max_block_chars: int = 4000) -> None:
        self._max_sentence_chars = max_sentence_chars
        self._max_block_chars = max_block_chars

    def build(self, source_text: str, char_start: int, char_end: int, scope: ContextScope) -> str:
        if not 0 <= char_start < char_end <= len(source_text):
            raise ValueError("token offsets are outside the source text")
        if scope is ContextScope.NONE:
            return ""
        if scope is ContextScope.SENTENCE:
            span = sentence_span(source_text, char_start, char_end)
            return window(source_text, span, char_start, char_end, self._max_sentence_chars)
        neighbours = 1 if scope is ContextScope.SECTION else 0
        span = block_span(source_text, char_start, char_end, neighbours)
        return window(source_text, span, char_start, char_end, self._max_block_chars)
