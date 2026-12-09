"""Page and sentence numbers from character offsets."""

from docpipe.application.splitting import BoundarySplitter
from docpipe.domain.positions import PositionIndex

TEXT = "One. Two!\fThree? Four.\n\nFive"


def test_first_character_is_page_zero_sentence_zero() -> None:
    index = PositionIndex(TEXT)
    assert (index.pages_before(0), index.sentences_before(0)) == (0, 0)


def test_sentences_count_up_after_each_terminator() -> None:
    index = PositionIndex(TEXT)
    starts = [TEXT.index(word) for word in ["One", "Two", "Three", "Four", "Five"]]
    assert [index.sentences_before(start) for start in starts] == [0, 1, 2, 3, 4]


def test_page_counts_form_feeds_before_the_offset() -> None:
    index = PositionIndex(TEXT)
    assert index.pages_before(TEXT.index("Two")) == 0
    assert index.pages_before(TEXT.index("Three")) == 1


def test_form_feed_itself_is_on_the_earlier_page() -> None:
    assert PositionIndex("a\fb").pages_before(1) == 0


def test_abbreviation_dot_without_space_is_not_a_sentence_end() -> None:
    index = PositionIndex("Version 3.5 shipped. Done")
    assert index.sentences_before(len("Version 3.5 shipped. ")) == 1


def test_numbering_agrees_with_the_splitter_across_parts() -> None:
    text = "Alpha one. Beta two.\fGamma three. Delta four. Epsilon five."
    whole = PositionIndex(text)
    for piece in BoundarySplitter(max_chars=25).split(text):
        local = PositionIndex(piece.text)
        for offset in range(len(piece.text)):
            absolute = piece.base_offset + offset
            assert piece.first_page + local.pages_before(offset) == 1 + whole.pages_before(absolute)
            assert piece.first_sentence + local.sentences_before(offset) == (
                1 + whole.sentences_before(absolute)
            )
