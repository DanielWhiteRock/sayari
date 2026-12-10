"""Where the splitter cuts a full window, and its behaviour at the size boundaries."""

import pytest

from docpipe.application.splitting import (
    PARAGRAPH_BREAK,
    SENTENCE_BREAK,
    BoundarySplitter,
    cut_point,
    last_match_end,
)


@pytest.mark.parametrize(
    ("window", "cut"),
    [
        ("ab\fcd", 3),
        ("a.\n\nb\fc. d", 6),
        ("\fabc", 1),
        ("ab\n\ncd. ef", 4),
        ("ab\n\ncd\n\nef", 8),
        ("ab\r\n\r\ncd", 6),
        ("ab\n \t\ncd", 6),
        ("ab. cd. ef", 8),
        ("ab! cd? ef", 8),
        ("ab.\ncd", 4),
        ("abcdef", 6),
        ("ab.", 3),
        ("a.b.c", 5),
    ],
)
def test_cut_prefers_page_then_paragraph_then_sentence_then_the_window_end(
    window: str, cut: int
) -> None:
    assert cut_point(window) == cut


@pytest.mark.parametrize(
    "window", ["ab\fcd", "\fabc", "ab\n\ncd", "ab. cd", "abcdef", ". ab", "\n\nab", "x"]
)
def test_a_cut_always_makes_progress_and_stays_inside_the_window(window: str) -> None:
    assert 0 < cut_point(window) <= len(window)


def test_last_match_end_is_the_end_of_the_final_match_or_none() -> None:
    assert last_match_end(SENTENCE_BREAK, "a. b! c") == 6
    assert last_match_end(PARAGRAPH_BREAK, "a\n\nb\n\n\nc") == 7
    assert last_match_end(SENTENCE_BREAK, "no sentence end") is None


def test_text_exactly_at_the_maximum_is_one_part() -> None:
    parts = BoundarySplitter(10).split("One. Two. ")
    assert [part.text for part in parts] == ["One. Two. "]


def test_one_character_over_the_maximum_makes_a_second_part() -> None:
    parts = BoundarySplitter(10).split("0123456789X")
    assert [(part.text, part.base_offset) for part in parts] == [("0123456789", 0), ("X", 10)]


def test_a_maximum_of_one_gives_every_character_its_own_part() -> None:
    parts = BoundarySplitter(1).split("a. b")
    assert [part.text for part in parts] == ["a", ".", " ", "b"]
    assert [part.base_offset for part in parts] == [0, 1, 2, 3]


def test_whitespace_after_a_boundary_stays_with_the_part_before_it() -> None:
    parts = BoundarySplitter(12).split("Alpha.   Beta gamma.")
    assert [part.text for part in parts] == ["Alpha.   ", "Beta gamma."]


def test_a_hard_cut_inside_a_sentence_does_not_start_a_new_sentence() -> None:
    parts = BoundarySplitter(5).split("abcdefghij. kl")
    assert [part.text for part in parts] == ["abcde", "fghij", ". kl"]
    assert [part.first_sentence for part in parts] == [1, 1, 1]


def test_consecutive_page_breaks_each_count_as_a_page() -> None:
    parts = BoundarySplitter(3).split("a\f\f\fb")
    assert [(part.text, part.first_page) for part in parts] == [("a\f\f", 1), ("\fb", 3)]


def test_part_numbering_continues_across_pages_and_sentences_together() -> None:
    text = "One. Two.\fThree. Four.\n\nFive."
    parts = BoundarySplitter(14).split(text)
    assert [part.text for part in parts] == ["One. Two.\f", "Three. Four.\n\n", "Five."]
    assert [(part.first_page, part.first_sentence) for part in parts] == [(1, 1), (2, 3), (2, 5)]
