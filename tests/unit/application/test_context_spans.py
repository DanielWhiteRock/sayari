"""The span arithmetic behind context windows: paragraphs, sentences and the size cap."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from docpipe.application.context import (
    OffsetContextBuilder,
    block_span,
    index_at,
    paragraph_spans,
    sentence_span,
    window,
)
from docpipe.domain.enums import ContextScope

BLOCKS = "One.\n\nTwo two.\n \t\nThree.\fFour"
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123"


def build(text: str, needle: str, scope: ContextScope, cap: int = 500) -> str:
    start = text.index(needle)
    return OffsetContextBuilder(cap).build(text, start, start + len(needle), scope)


def test_paragraphs_are_separated_by_blank_lines_whitespace_only_lines_and_page_breaks() -> None:
    spans = paragraph_spans(BLOCKS)
    assert [BLOCKS[start:end] for start, end in spans] == ["One.", "Two two.", "Three.", "Four"]


@pytest.mark.parametrize(
    ("text", "paragraphs"),
    [
        ("A\nB", ["A\nB"]),
        ("\n\nA", ["A"]),
        ("A\n\n", ["A"]),
        ("A\n\n\n\nB", ["A", "B"]),
        ("A\f\fB", ["A", "B"]),
        ("A\r\n\r\nB", ["A\r", "B"]),
        ("", [""]),
    ],
)
def test_paragraph_edges(text: str, paragraphs: list[str]) -> None:
    assert [text[start:end] for start, end in paragraph_spans(text)] == paragraphs


@pytest.mark.parametrize(
    ("position", "paragraph"),
    [(0, 0), (3, 0), (4, 0), (5, 0), (6, 1), (13, 1), (17, 1), (18, 2), (25, 3), (28, 3)],
)
def test_a_position_belongs_to_the_last_paragraph_starting_at_or_before_it(
    position: int, paragraph: int
) -> None:
    assert index_at(paragraph_spans(BLOCKS), position) == paragraph


@pytest.mark.parametrize(
    ("neighbours", "expected"),
    [(0, "Two two."), (1, "One.\n\nTwo two.\n \t\nThree."), (9, BLOCKS)],
)
def test_block_span_widens_by_whole_paragraphs_and_stops_at_the_text_edges(
    neighbours: int, expected: str
) -> None:
    start = BLOCKS.index("two")
    left, right = block_span(BLOCKS, start, start + 3, neighbours)
    assert BLOCKS[left:right] == expected


def test_a_token_reaching_across_a_break_takes_both_paragraphs() -> None:
    start, end = BLOCKS.index("ne."), BLOCKS.index("Two") + 3
    left, right = block_span(BLOCKS, start, end, neighbours=0)
    assert BLOCKS[left:right] == "One.\n\nTwo two."


@pytest.mark.parametrize(
    ("word", "sentence"),
    [("A", "A b."), ("C", "C d!"), ("E", "E f?"), ("G", "G h")],
)
def test_sentences_end_at_a_full_stop_exclamation_or_question_mark(
    word: str, sentence: str
) -> None:
    text = "A b. C d! E f? G h"
    start = text.index(word)
    left, right = sentence_span(text, start, start + 1)
    assert text[left:right] == sentence


def test_a_decimal_point_does_not_end_a_sentence() -> None:
    text = "Version 3.5 shipped. John came."
    assert build(text, "shipped", ContextScope.SENTENCE) == "Version 3.5 shipped."
    assert build(text, "3.5", ContextScope.SENTENCE) == "Version 3.5 shipped."


def test_a_token_that_ends_with_a_full_stop_closes_its_sentence_there() -> None:
    text = "He moved to the U.S. in May. Bye."
    assert build(text, "U.S.", ContextScope.SENTENCE) == "He moved to the U.S."


def test_a_paragraph_without_sentence_punctuation_is_one_sentence() -> None:
    text = "No full stop here\n\nNext paragraph."
    assert build(text, "full", ContextScope.SENTENCE) == "No full stop here"


def test_the_last_token_of_the_text_is_accepted() -> None:
    text = "Short. The end"
    assert build(text, "end", ContextScope.SENTENCE) == "The end"


def test_surrounding_whitespace_is_trimmed_from_the_context() -> None:
    assert build("  padded token  \n\nnext", "token", ContextScope.PARAGRAPH) == "padded token"


def test_section_of_the_last_paragraph_reaches_back_but_not_forward() -> None:
    text = "First para.\n\nSecond para.\n\nThird para."
    assert build(text, "Third", ContextScope.SECTION) == "Second para.\n\nThird para."


def test_section_of_a_single_paragraph_text_is_the_whole_text() -> None:
    text = "Only one. Paragraph here."
    assert build(text, "Paragraph", ContextScope.SECTION) == text


def test_a_token_across_two_paragraphs_gets_both_in_every_scope_but_none() -> None:
    text = "First para.\n\nSecond para.\n\nThird para."
    needle = "para.\n\nSecond"
    assert build(text, needle, ContextScope.SENTENCE) == "First para.\n\nSecond para."
    assert build(text, needle, ContextScope.PARAGRAPH) == "First para.\n\nSecond para."
    assert build(text, needle, ContextScope.SECTION) == text


def test_offsets_are_checked_even_when_no_context_is_wanted() -> None:
    with pytest.raises(ValueError, match="outside the source text"):
        OffsetContextBuilder(500).build("short", 2, 99, ContextScope.NONE)


def test_a_span_within_the_cap_is_returned_whole() -> None:
    assert window(ALPHABET, (5, 12), 6, 7, cap=10) == "fghijkl"
    assert window(ALPHABET, (0, 10), 6, 7, cap=10) == "abcdefghij"


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (14, 16, "klmnopqrst"),
        (0, 2, "abcdefghij"),
        (28, 30, "uvwxyz0123"),
        (13, 16, "klmnopqrst"),
    ],
)
def test_a_long_span_is_cut_to_the_cap_centred_on_the_token_and_kept_inside_the_span(
    start: int, end: int, expected: str
) -> None:
    assert window(ALPHABET, (0, 30), start, end, cap=10) == expected


def test_the_cut_never_reaches_outside_the_span() -> None:
    assert window(ALPHABET, (5, 25), 6, 8, cap=10) == "fghijklmno"
    assert window(ALPHABET, (5, 25), 23, 25, cap=10) == "pqrstuvwxy"


@pytest.mark.parametrize("cap", [10, 9])
def test_a_token_as_long_as_the_cap_or_longer_is_returned_alone(cap: int) -> None:
    assert window(ALPHABET, (0, 30), 10, 20, cap=cap) == "klmnopqrst"


@given(st.data())
def test_a_window_holds_the_token_and_respects_the_cap(data: st.DataObject) -> None:
    left = data.draw(st.integers(0, 10))
    right = data.draw(st.integers(left + 1, 30))
    start = data.draw(st.integers(left, right - 1))
    end = data.draw(st.integers(start + 1, right))
    cap = data.draw(st.integers(1, 30))
    cut = window(ALPHABET, (left, right), start, end, cap)
    assert ALPHABET[start:end] in cut
    assert len(cut) <= max(cap, end - start)
    assert cut in ALPHABET[left:right]
