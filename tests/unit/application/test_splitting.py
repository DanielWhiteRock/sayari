"""The splitter must never lose, duplicate or move a character."""

from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from docpipe.application.splitting import BoundarySplitter

SURROGATES: tuple[Literal["Cs"]] = ("Cs",)
ANY_TEXT = st.text(alphabet=st.characters(exclude_categories=SURROGATES), max_size=3000)
PROSE = st.lists(
    st.sampled_from(["Alpha beta. ", "Gamma!\n\n", "Delta?\f", "Été 🎉 naïve. ", "x", " ", "\n"]),
    max_size=200,
).map("".join)


@given(ANY_TEXT, st.integers(50, 400))
def test_parts_rebuild_the_text_exactly(text: str, max_chars: int) -> None:
    parts = BoundarySplitter(max_chars).split(text)
    assert "".join(part.text for part in parts) == text


@given(PROSE, st.integers(5, 60))
@settings(max_examples=200)
def test_base_offsets_point_at_each_part(text: str, max_chars: int) -> None:
    for part in BoundarySplitter(max_chars).split(text):
        assert text[part.base_offset : part.base_offset + len(part.text)] == part.text


@given(PROSE, st.integers(5, 60))
def test_no_part_exceeds_the_maximum_or_is_empty(text: str, max_chars: int) -> None:
    for part in BoundarySplitter(max_chars).split(text):
        assert 0 < len(part.text) <= max_chars


def test_empty_text_gives_no_parts() -> None:
    assert BoundarySplitter(100).split("") == []


def test_short_text_is_one_part() -> None:
    parts = BoundarySplitter(100).split("One sentence only.")
    assert len(parts) == 1
    assert parts[0].base_offset == 0 and parts[0].first_page == 1 and parts[0].first_sentence == 1


def test_first_page_counts_form_feeds_before_the_part() -> None:
    parts = BoundarySplitter(10).split("aaaa.\fbbbb.\fcccc.")
    assert [part.first_page for part in parts] == [1, 2, 3]
    assert [part.text for part in parts] == ["aaaa.\f", "bbbb.\f", "cccc."]


def test_prefers_page_break_over_paragraph_break() -> None:
    text = "Aaa.\n\nBbb.\fCcc. Ddd."
    parts = BoundarySplitter(14).split(text)
    assert parts[0].text == "Aaa.\n\nBbb.\f"


def test_prefers_paragraph_break_over_sentence_end() -> None:
    text = "Aaa. Bbb.\n\nCcc. Ddd. Eee."
    parts = BoundarySplitter(16).split(text)
    assert parts[0].text == "Aaa. Bbb.\n\n"


def test_never_cuts_inside_a_sentence_when_a_boundary_fits() -> None:
    text = "First sentence here. Second sentence here. Third one."
    parts = BoundarySplitter(30).split(text)
    assert [part.text for part in parts] == [
        "First sentence here. ",
        "Second sentence here. ",
        "Third one.",
    ]


def test_unbroken_run_longer_than_max_is_hard_cut() -> None:
    text = "x" * 25
    parts = BoundarySplitter(10).split(text)
    assert [len(part.text) for part in parts] == [10, 10, 5]
    assert "".join(part.text for part in parts) == text


def test_first_sentence_counts_sentences_before_the_part() -> None:
    text = "One. Two! Three? Four."
    parts = BoundarySplitter(11).split(text)
    assert [part.text for part in parts] == ["One. Two! ", "Three? ", "Four."]
    assert [part.first_sentence for part in parts] == [1, 3, 4]


def test_non_ascii_text_is_split_by_characters_not_bytes() -> None:
    text = "Zoë naïve 🎉. " * 4
    parts = BoundarySplitter(14).split(text)
    assert "".join(part.text for part in parts) == text
    assert all(len(part.text) <= 14 for part in parts)


@pytest.mark.parametrize("bad", [0, -5])
def test_maximum_must_be_positive(bad: int) -> None:
    with pytest.raises(ValueError):
        BoundarySplitter(bad)
