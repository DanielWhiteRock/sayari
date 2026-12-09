"""Capitalised words the model left uncovered become candidates for the LLM to decide."""

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan
from docpipe.infrastructure.nlp.proper_nouns import CANDIDATE_LABEL, add_proper_nouns


def found(text: str, *already: str) -> list[str]:
    """Texts of the candidates added to a document where `already` were found before."""
    existing: list[Banded] = [
        (RawSpan(start=text.index(a), end=text.index(a) + len(a), label="ORG"), NlpConfidence.LOW)
        for a in already
    ]
    result = add_proper_nouns(text, existing)
    assert all(item in result for item in existing), "existing spans are kept"
    added = [item for item in result if item not in existing]
    assert all(span.label == CANDIDATE_LABEL and band is NlpConfidence.LOW for span, band in added)
    assert [s.start for s, _ in result] == sorted(s.start for s, _ in result)
    return [text[span.start : span.end] for span, _ in added]


def test_capitalised_words_inside_a_sentence_are_candidates() -> None:
    text = "She posted the letter on Instagram, wrote Jayesh Pagar of the News Tribune."
    assert found(text) == ["Instagram", "Jayesh Pagar", "News Tribune"]


def test_a_single_capitalised_word_starting_a_sentence_is_not_a_candidate() -> None:
    text = 'Analysts agreed. Shares rose. However, the deal with Odesa held. "Fine," said Bo.'
    assert found(text) == ["Odesa"]


def test_a_sentence_can_start_with_a_name_of_several_words() -> None:
    text = "Lord Byron left. The Reform Club stayed. In Paris it rained. Sports Illustrated ran it."
    assert found(text) == ["Lord Byron", "Reform Club", "Paris", "Sports Illustrated"]


def test_text_already_covered_is_left_alone() -> None:
    text = "He joined Acme Corp in Berlin and met Dana Scully there."
    assert found(text, "Acme Corp", "Dana Scully") == ["Berlin"]


def test_headings_pronouns_calendar_words_and_shouting_are_not_names() -> None:
    text = (
        "FOR IMMEDIATE RELEASE: Strategic Partnership Announced\n\n"
        "Then I said that on Monday in March the plan, which He and They liked, was OK. "
        "ACTION: Notice of open meeting. The board, i.e. UNESCO, agreed."
    )
    assert found(text) == ["UNESCO"]


def test_names_keep_inner_punctuation_but_not_what_follows() -> None:
    text = "We read it on MLB.com. Later O'Brien and Jean-Luc met at Mary's, said AT&T."
    assert found(text) == ["MLB.com", "O'Brien", "Jean-Luc", "Mary", "AT&T"]


def test_an_ordinary_word_opening_a_sentence_is_not_part_of_the_name() -> None:
    text = "Meanwhile Google waited. Shares Corp fell as shares do. Yesterday Dana Scully left."
    assert found(text) == ["Google", "Corp", "Dana Scully"]


def test_words_inside_urls_paths_and_identifiers_are_not_candidates() -> None:
    text = "It is at https://example.org/wiki/Eiffel_Tower or in docs/Read_Me and by x@Corp.com."
    assert found(text) == []


def test_only_a_short_line_is_a_heading() -> None:
    text = (
        "Sources\n\n"
        "A note sent to the team was reported by the News Tribune, then by Jayesh Pagar of "
        "Sports Illustrated, and it was later confirmed on MLB.com, February 26, 2026\n"
    )
    assert found(text) == ["News Tribune", "Jayesh Pagar", "Sports Illustrated", "MLB.com"]
