"""Edges of page and sentence counting: text ends, stacked punctuation, repeated breaks."""

from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from docpipe.domain.positions import PositionIndex

PROSE = st.lists(
    st.sampled_from(
        ["Alpha beta. ", "Gamma!\n", "Delta?\f", "3.5 ", "e.g.", "...", " ", "\f", "x"]
    ),
    max_size=40,
).map("".join)


@pytest.mark.parametrize(
    ("text", "offset", "sentences"),
    [
        ("One. Two.", 9, 2),
        ("One. Two", 3, 0),
        ("One. Two", 4, 1),
        ("One. Two", 5, 1),
        ("End.\nNext", 5, 1),
        ("Really?! Yes.", 9, 1),
        ("Wait... what", 8, 1),
        ("e.g.x and i.e.y", 15, 0),
        ("No end", 6, 0),
        ("", 0, 0),
    ],
)
def test_a_sentence_ends_at_punctuation_followed_by_whitespace_or_the_end_of_the_text(
    text: str, offset: int, sentences: int
) -> None:
    assert PositionIndex(text).sentences_before(offset) == sentences


@pytest.mark.parametrize(
    ("text", "offset", "pages"),
    [("a\f\fb", 3, 2), ("a\f\fb", 2, 1), ("\fa", 0, 0), ("\fa", 1, 1), ("ab", 2, 0), ("", 0, 0)],
)
def test_every_form_feed_before_the_offset_is_one_page(text: str, offset: int, pages: int) -> None:
    assert PositionIndex(text).pages_before(offset) == pages


def test_an_offset_past_the_end_counts_everything_in_the_text() -> None:
    index = PositionIndex("One.\fTwo.\fThree.")
    assert (index.pages_before(10_000), index.sentences_before(10_000)) == (2, 3)


@given(PROSE)
def test_counts_never_go_down_and_rise_by_at_most_one_per_character(text: str) -> None:
    index = PositionIndex(text)
    pages = [index.pages_before(offset) for offset in range(len(text) + 1)]
    sentences = [index.sentences_before(offset) for offset in range(len(text) + 1)]
    for counts in (pages, sentences):
        steps = [later - earlier for earlier, later in pairwise(counts)]
        assert all(step in (0, 1) for step in steps)
    assert pages[-1] == text.count("\f")
