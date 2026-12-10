"""Capitalised words the model left uncovered become candidates for the LLM to decide."""

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan
from docpipe.infrastructure.nlp.proper_nouns import CANDIDATE_LABEL, add_proper_nouns

LOW, HIGH = NlpConfidence.LOW, NlpConfidence.HIGH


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


def test_a_name_found_in_part_is_extended_to_the_whole_run() -> None:
    text = "The paper by Ashish Vaswani and Niki Parmar cites the Toronto Blue Jays case."
    partial: list[Banded] = [
        (RawSpan(start=text.index("Ashish"), end=text.index("Ashish") + 6, label="NORP"), LOW),
        (RawSpan(start=text.index("Parmar"), end=text.index("Parmar") + 6, label="PERSON"), LOW),
        (RawSpan(start=text.index("Toronto"), end=text.index("Toronto") + 7, label="GPE"), HIGH),
    ]
    result = add_proper_nouns(text, partial)
    assert [(text[s.start : s.end], s.label, band) for s, band in result] == [
        ("Ashish Vaswani", "NORP", LOW),
        ("Niki Parmar", "PERSON", LOW),
        ("Toronto", "GPE", HIGH),
        ("Blue Jays", "MISC", LOW),
    ], "a rule-certain span is never changed; what is left beside it is its own candidate"


def test_extension_takes_no_title_and_no_word_that_only_opens_the_sentence() -> None:
    text = "Contact Laura Bianchi now. He met Professor Henri Becquerel there."
    partial: list[Banded] = [
        (RawSpan(start=text.index("Laura"), end=text.index("Laura") + 13, label="PERSON"), LOW),
        (RawSpan(start=text.index("Henri"), end=text.index("Henri") + 5, label="PERSON"), LOW),
    ]
    result = add_proper_nouns(text, partial)
    assert [text[s.start : s.end] for s, _ in result] == ["Laura Bianchi", "Henri Becquerel"]


def test_a_first_name_opening_the_sentence_joins_the_surname_the_model_found() -> None:
    text = "It was said by the board. Isabel Moreno, Vice President at Verdant Farms, will lead."
    surname = text.index("Moreno")
    partial: list[Banded] = [
        (RawSpan(start=surname, end=surname + len("Moreno"), label="PERSON"), LOW),
    ]
    result = add_proper_nouns(text, partial)
    assert ("Isabel Moreno", "PERSON") in [(text[s.start : s.end], s.label) for s, _ in result]


def test_a_back_quoted_identifier_is_a_candidate() -> None:
    text = "It uses `chardet` or `charset_normalizer`, lets `pip` run, and sets `verify=False`."
    assert found(text) == ["chardet", "charset_normalizer", "pip"]
    assert found(text, "chardet") == ["charset_normalizer", "pip"]


def test_neighbouring_uncertain_names_in_one_run_are_one_name() -> None:
    text = "They built the Toyota Corolla and visited Paris, France and the French Riviera."
    pieces: list[Banded] = [
        (RawSpan(start=text.index("Toyota"), end=text.index("Toyota") + 6, label="ORG"), LOW),
        (RawSpan(start=text.index("Corolla"), end=text.index("Corolla") + 7, label="PRODUCT"), LOW),
        (RawSpan(start=text.index("Paris"), end=text.index("Paris") + 5, label="GPE"), LOW),
        (RawSpan(start=text.index("France"), end=text.index("France") + 6, label="GPE"), LOW),
        (RawSpan(start=text.index("French"), end=text.index("French") + 6, label="NORP"), LOW),
        (RawSpan(start=text.index("Riviera"), end=text.index("Riviera") + 7, label="LOC"), LOW),
    ]
    result = add_proper_nouns(text, pieces)
    assert [(text[s.start : s.end], s.label) for s, _ in result] == [
        ("Toyota Corolla", "PRODUCT"), ("Paris", "GPE"), ("France", "GPE"),
        ("French", "NORP"), ("Riviera", "LOC"),
    ]  # fmt: skip


def test_a_name_may_end_in_a_letter_or_a_roman_numeral() -> None:
    text = "It used the Type A engine before World War II, and then I left with Saturn V."
    assert found(text) == ["Type A", "World War II", "Saturn V"]


def test_a_name_in_a_script_without_capitals_is_a_candidate() -> None:
    text = "Kyoto (京都) and Toyota (トヨタ自動車) and Tel Aviv (תל אביב)."
    assert found(text, "Kyoto", "Toyota", "Tel Aviv") == [
        "京都", "トヨタ自動車", "תל אביב",
    ]  # fmt: skip


def test_a_headline_above_a_byline_is_a_title() -> None:
    text = "Language Models are Few-Shot Learners\n\nBy Tom Brown and others\n\nRecent work shows."
    partial: list[Banded] = [
        (RawSpan(start=0, end=15, label="ORG"), LOW),
        (RawSpan(start=text.index("Tom"), end=text.index("Tom") + 9, label="PERSON"), LOW),
    ]
    result = add_proper_nouns(text, partial)
    assert [(text[s.start : s.end], s.label) for s, _ in result] == [
        ("Language Models are Few-Shot Learners", "WORK_OF_ART"), ("Tom Brown", "PERSON"),
    ]  # fmt: skip
