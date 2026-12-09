"""Split a document into parts on natural boundaries, never losing a character."""

import re

from docpipe.domain.entities import DocumentPart
from docpipe.domain.positions import PAGE_BREAK, PositionIndex

PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
SENTENCE_BREAK = re.compile(r"[.!?]\s+")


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
        index = PositionIndex(text)
        parts: list[DocumentPart] = []
        position = 0
        while position < len(text):
            length = self._part_length(text, position)
            parts.append(
                DocumentPart(
                    text=text[position : position + length],
                    base_offset=position,
                    first_page=1 + index.pages_before(position),
                    first_sentence=1 + index.sentences_before(position),
                )
            )
            position += length
        return parts

    def _part_length(self, text: str, position: int) -> int:
        remaining = len(text) - position
        if remaining <= self._max_chars:
            return remaining
        return cut_point(text[position : position + self._max_chars])
