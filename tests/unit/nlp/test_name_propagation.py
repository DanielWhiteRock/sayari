"""A name found once is found everywhere it stands alone in the same document."""

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan
from docpipe.infrastructure.nlp.name_propagation import propagate_names

LOW, HIGH = NlpConfidence.LOW, NlpConfidence.HIGH


def spans(text: str, *found: tuple[str, str]) -> list[Banded]:
    """One span per (text, label), each placed at its first occurrence."""
    return [
        (RawSpan(start=text.index(part), end=text.index(part) + len(part), label=label), LOW)
        for part, label in found
    ]


def texts(text: str, items: list[Banded]) -> list[tuple[str, str, NlpConfidence]]:
    return [(text[span.start : span.end], span.label, band) for span, band in items]


def test_a_surname_alone_is_found_after_the_full_name() -> None:
    text = "She married William King in 1835. King was a Baron. Later King's estate grew."
    result = propagate_names(text, spans(text, ("William King", "PERSON")))
    assert texts(text, result) == [
        ("William King", "PERSON", LOW), ("King", "PERSON", LOW), ("King", "PERSON", LOW),
    ]  # fmt: skip


def test_a_whole_name_is_found_again_for_any_named_type() -> None:
    text = "Toyota was founded in 1937. Today Toyota sells cars; Toyotas are common."
    result = propagate_names(text, spans(text, ("Toyota", "ORG")))
    assert texts(text, result) == [("Toyota", "ORG", LOW), ("Toyota", "ORG", LOW)]


def test_nothing_is_added_inside_or_over_an_existing_span() -> None:
    text = "Theresa May spoke in May 2019. May declined to comment on New York or York."
    found = spans(text, ("Theresa May", "PERSON"), ("May 2019", "DATE"), ("New York", "GPE"))
    result = texts(text, propagate_names(text, found))
    assert ("May", "PERSON", LOW) in result and len(result) == 4
    assert all(item[0] != "York" for item in result), "part of a place name is not a place"


def test_short_lowercase_and_numeric_texts_do_not_spread() -> None:
    text = "Al Smith paid 12 dollars. Al left. He paid 12 again in the spring, said smith."
    found = spans(text, ("Al Smith", "PERSON"), ("12", "CARDINAL"))
    assert len(propagate_names(text, found)) == 2


def test_the_most_common_label_of_a_name_wins_and_bands_are_kept() -> None:
    text = "Lovelace wrote. Lovelace studied. Lovelace is remembered. So Lovelace and Lovelace"
    first = RawSpan(start=0, end=8, label="ORG")
    second = RawSpan(start=16, end=24, label="PERSON")
    third = RawSpan(start=34, end=42, label="PERSON")
    result = propagate_names(text, [(first, HIGH), (second, LOW), (third, LOW)])
    assert texts(text, result)[0] == ("Lovelace", "ORG", HIGH), "existing spans are untouched"
    assert [item[1] for item in texts(text, result)[3:]] == ["PERSON", "PERSON"]


def test_a_name_next_to_another_capitalised_word_is_part_of_a_longer_name() -> None:
    text = (
        "Marie Curie won. The Curie Institute opened. Tel Aviv grew; Greater Tel Aviv too. "
        "Later Curie left. Curie, Marie said, was tired."
    )
    found = spans(text, ("Marie Curie", "PERSON"), ("Tel Aviv", "GPE"))
    result = texts(text, propagate_names(text, found))
    assert result == [
        ("Marie Curie", "PERSON", LOW), ("Tel Aviv", "GPE", LOW), ("Curie", "PERSON", LOW),
        ("Curie", "PERSON", LOW), ("Marie", "PERSON", LOW),
    ]  # fmt: skip


def test_a_name_inside_a_url_or_identifier_is_not_an_occurrence() -> None:
    text = "Marie Curie won. Source: https://example.org/wiki/Marie_Curie and curie@Curie.org"
    assert len(propagate_names(text, spans(text, ("Marie Curie", "PERSON")))) == 1
