"""Context is cut from the source text by offset: sentence, paragraph or section."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from docpipe.application.context import OffsetContextBuilder
from docpipe.domain.enums import ContextScope

DOC = (
    "Intro paragraph. It has two sentences.\n\n"
    "Alpha one. John Smith works at Acme Corp. Omega.\n\n"
    "Closing paragraph here.\n\n"
    "Appendix text."
)


def span(text: str, needle: str) -> tuple[int, int]:
    start = text.index(needle)
    return start, start + len(needle)


def build(scope: ContextScope, needle: str = "John Smith", text: str = DOC) -> str:
    start, end = span(text, needle)
    return OffsetContextBuilder(500).build(text, start, end, scope)


def test_none_scope_returns_empty_string() -> None:
    assert build(ContextScope.NONE) == ""


def test_sentence_scope_returns_the_enclosing_sentence() -> None:
    assert build(ContextScope.SENTENCE) == "John Smith works at Acme Corp."


def test_sentence_scope_for_first_sentence_of_document() -> None:
    assert build(ContextScope.SENTENCE, "Intro") == "Intro paragraph."


def test_sentence_scope_for_last_sentence_without_trailing_space() -> None:
    assert build(ContextScope.SENTENCE, "Appendix") == "Appendix text."


def test_sentence_does_not_cross_a_paragraph_break() -> None:
    text = "Heading without full stop\n\nJohn Smith arrived. Later."
    assert build(ContextScope.SENTENCE, "John Smith", text) == "John Smith arrived."


def test_paragraph_scope_returns_the_enclosing_paragraph() -> None:
    assert build(ContextScope.PARAGRAPH) == "Alpha one. John Smith works at Acme Corp. Omega."


def test_section_scope_adds_one_paragraph_each_side() -> None:
    expected = (
        "Intro paragraph. It has two sentences.\n\n"
        "Alpha one. John Smith works at Acme Corp. Omega.\n\n"
        "Closing paragraph here."
    )
    assert build(ContextScope.SECTION) == expected


def test_section_at_document_start_has_no_previous_paragraph() -> None:
    expected = (
        "Intro paragraph. It has two sentences.\n\nAlpha one. John Smith works at Acme Corp. Omega."
    )
    assert build(ContextScope.SECTION, "Intro") == expected


def test_page_break_separates_paragraphs() -> None:
    text = "Page one text.\fJohn Smith on page two.\fPage three."
    assert build(ContextScope.PARAGRAPH, "John Smith", text) == "John Smith on page two."


def test_sentence_longer_than_cap_is_windowed_around_the_token() -> None:
    text = ("word " * 200) + "TOKEN " + ("word " * 200) + "end."
    start, end = span(text, "TOKEN")
    context = OffsetContextBuilder(50).build(text, start, end, ContextScope.SENTENCE)
    assert len(context) <= 50 and "TOKEN" in context


def test_paragraph_longer_than_block_cap_is_windowed() -> None:
    text = ("Sentence number one. " * 500) + "TOKEN here. " + ("More text. " * 500)
    start, end = span(text, "TOKEN")
    builder = OffsetContextBuilder(500, max_block_chars=1000)
    context = builder.build(text, start, end, ContextScope.PARAGRAPH)
    assert len(context) <= 1000 and "TOKEN" in context


def test_emoji_and_accents_keep_character_offsets() -> None:
    text = "Café 🎉 opened. Zoë Müller met José at Señor Tapas. Done."
    assert build(ContextScope.SENTENCE, "Zoë Müller", text) == "Zoë Müller met José at Señor Tapas."


def test_token_longer_than_cap_is_returned_whole() -> None:
    text = "A " + "x" * 80 + " b."
    start, end = span(text, "x" * 80)
    context = OffsetContextBuilder(20).build(text, start, end, ContextScope.SENTENCE)
    assert context == "x" * 80


@pytest.mark.parametrize("start,end", [(-1, 3), (5, 5), (10, 4), (0, 10_000)])
def test_invalid_offsets_are_rejected(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        OffsetContextBuilder(500).build(DOC, start, end, ContextScope.SENTENCE)


@given(st.integers(0, len(DOC) - 2), st.integers(1, 8), st.sampled_from(list(ContextScope)))
def test_context_always_contains_the_token_text(
    start: int, length: int, scope: ContextScope
) -> None:
    end = min(start + length, len(DOC))
    token = DOC[start:end]
    context = OffsetContextBuilder(500).build(DOC, start, end, scope)
    if scope is not ContextScope.NONE and token.strip():
        assert token.strip() in context
