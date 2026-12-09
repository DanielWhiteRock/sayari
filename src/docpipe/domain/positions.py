"""Page and sentence numbers from character offsets. One rule, used everywhere."""

import re
from bisect import bisect_left, bisect_right

PAGE_BREAK = "\f"
SENTENCE_END = re.compile(r"[.!?](?=\s|\Z)")


class PositionIndex:
    """Counts the page breaks and sentence ends that come before an offset in a text."""

    def __init__(self, text: str) -> None:
        self._page_breaks = [match.start() for match in re.finditer(PAGE_BREAK, text)]
        self._sentence_ends = [match.end() for match in SENTENCE_END.finditer(text)]

    def pages_before(self, offset: int) -> int:
        return bisect_left(self._page_breaks, offset)

    def sentences_before(self, offset: int) -> int:
        return bisect_right(self._sentence_ends, offset)
