"""Pieces of one name that were found apart are joined."""

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan
from docpipe.infrastructure.nlp.name_joining import join_names

LOW, HIGH = NlpConfidence.LOW, NlpConfidence.HIGH


def spans(text: str, *found: tuple[str, str], band: NlpConfidence = LOW) -> list[Banded]:
    return [
        (RawSpan(start=text.index(part), end=text.index(part) + len(part), label=label), band)
        for part, label in found
    ]


def texts(text: str, items: list[Banded]) -> list[tuple[str, str]]:
    return [(text[span.start : span.end], span.label) for span, _ in items]


def test_a_name_and_its_number_are_one_name() -> None:
    text = "Apollo 11 flew before the Boeing 747 did."
    found = spans(
        text, ("Apollo", "MISC"), ("11", "CARDINAL"), ("Boeing", "ORG"), ("747", "CARDINAL")
    )
    assert texts(text, join_names(text, found)) == [("Apollo 11", "MISC"), ("Boeing 747", "ORG")]


def test_a_number_after_a_label_word_a_person_or_a_place_stays_a_number() -> None:
    text = "See Section 5 and Invoice 482, sent by Dana 3 times from Paris 15 days ago."
    found = spans(
        text, ("Section", "MISC"), ("5", "CARDINAL"), ("Invoice", "MISC"), ("482", "CARDINAL"),
        ("Dana", "PERSON"), ("3", "CARDINAL"), ("Paris", "GPE"), ("15 days", "DATE"),
    )  # fmt: skip
    assert join_names(text, found) == found


def test_a_long_number_or_a_certain_span_is_never_joined() -> None:
    text = "Apollo 48213 and Gemini 12 flew."
    found = spans(text, ("Apollo", "MISC"), ("48213", "CARDINAL"))
    certain = spans(text, ("Gemini", "PRODUCT"), ("12", "CARDINAL"), band=HIGH)
    assert join_names(text, found + certain) == found + certain


def test_a_name_broken_after_of_is_one_name() -> None:
    text = "The City of Moreton Bay Council met the Bank of the Northern Rivers today."
    found = spans(
        text, ("City of", "GPE"), ("Moreton Bay Council", "ORG"),
        ("Bank of the", "ORG"), ("Northern Rivers", "LOC"),
    )  # fmt: skip
    assert texts(text, join_names(text, found)) == [
        ("City of Moreton Bay Council", "ORG"), ("Bank of the Northern Rivers", "LOC"),
    ]  # fmt: skip  # the label is only a hint: the classifier decides


def test_a_year_before_an_event_stays_a_date() -> None:
    text = "The 1889 World's Fair opened."  # the golden set annotates the year on its own
    found = spans(text, ("1889", "DATE"), ("World's Fair", "EVENT"))
    assert join_names(text, found) == found


def test_two_unknown_names_around_of_the_are_one_name() -> None:
    text = "The Congress of the People met the Mayor of the City and London of the Tories."
    found = spans(
        text, ("Congress", "MISC"), ("People", "MISC"), ("London", "GPE"), ("Tories", "MISC")
    )
    assert texts(text, join_names(text, found)) == [
        ("Congress of the People", "MISC"), ("London", "GPE"), ("Tories", "MISC"),
    ]  # fmt: skip
