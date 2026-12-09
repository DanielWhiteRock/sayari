"""Split a document into parts on natural boundaries, never losing a character."""

import re
from bisect import bisect_right

from docpipe.domain.entities import DocumentPart

PAGE_BREAK = "\f"
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
SENTENCE_BREAK = re.compile(r"[.!?]\s+")
SENTENCE_END = re.compile(r"[.!?](?=\s|\Z)")


def last_match_end(pattern: re.Pattern[str], window: str) -> int | None:
    """End position of the last match of pattern in window, if any."""
    end = None
    for match in pattern.finditer(window):
        end = match.end()
    return end


def cut_point(window: str) -> int:
    """Where to cut a full window: page break, then paragraph, then sentence, then hard."""
    page = window.rfind(PAGE_BREAK)
    if page >= 0:
        return page + 1
    for pattern in (PARAGRAPH_BREAK, SENTENCE_BREAK):
        end = last_match_end(pattern, window)
        if end is not None:
            return end
    return len(window)


class BoundarySplitter:
    """Splits text into parts of at most max_chars characters."""

    def __init__(self, max_chars: int) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self._max_chars = max_chars

    def split(self, text: str) -> list[DocumentPart]:
        page_breaks = [match.start() for match in re.finditer(PAGE_BREAK, text)]
        sentence_ends = [match.end() for match in SENTENCE_END.finditer(text)]
        parts: list[DocumentPart] = []
        position = 0
        while position < len(text):
            length = self._part_length(text, position)
            parts.append(
                DocumentPart(
                    text=text[position : position + length],
                    base_offset=position,
                    first_page=1 + bisect_right(page_breaks, position - 1),
                    first_sentence=1 + bisect_right(sentence_ends, position),
                )
            )
            position += length
        return parts

    def _part_length(self, text: str, position: int) -> int:
        remaining = len(text) - position
        if remaining <= self._max_chars:
            return remaining
        return cut_point(text[position : position + self._max_chars])
