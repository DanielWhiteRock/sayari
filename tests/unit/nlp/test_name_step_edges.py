"""Joining, spreading and proposing names at their edges.

The neighbouring test files show each step's typical cases. These are the boundaries a
change is most likely to move without anyone noticing: what counts as "next to", which
neighbours of a name still let it stand alone, and what a candidate may contain.
"""

import pytest

from docpipe.infrastructure.nlp.band_merge import Banded
from docpipe.infrastructure.nlp.name_joining import join_names
from docpipe.infrastructure.nlp.name_propagation import propagate_names
from docpipe.infrastructure.nlp.proper_nouns import add_proper_nouns
from tests.support.nlp_extra import HIGH, LOW, banded, overlapping, shown, span_over


def texts(text: str, items: list[Banded]) -> list[str]:
    return [value for value, _, _ in shown(text, items)]


@pytest.mark.parametrize(
    ("text", "number", "expected"),
    [
        ("The Apollo 11b flew.", "11b", ["Apollo 11b"]),  # a model letter belongs to the number
        ("The Apollo 1234 flew.", "1234", ["Apollo", "1234"]),  # four digits: a year, an id
        ("The Apollo  11 flew.", "11", ["Apollo", "11"]),  # not written as one name
        ("The Apollo\n11 flew.", "11", ["Apollo", "11"]),
        ("The Apollo, 11 flew.", "11", ["Apollo", "11"]),
        ("With 11 Apollo flew.", "11", ["11", "Apollo"]),  # a count before a name is a count
    ],
)
def test_a_name_takes_only_a_short_number_one_space_after_it(
    text: str, number: str, expected: list[str]
) -> None:
    found = [banded(text, "Apollo", "PRODUCT"), banded(text, number, "CARDINAL")]
    assert texts(text, join_names(text, found)) == expected


def test_the_last_word_of_a_name_decides_whether_its_number_is_a_label() -> None:
    text = "At Flight Level 350 the Boeing Company 747 met Area 51 traffic on Route 66."
    found = [
        banded(text, "Flight Level", "MISC"), banded(text, "350", "CARDINAL"),
        banded(text, "Boeing Company", "ORG"), banded(text, "747", "CARDINAL"),
        banded(text, "Area", "MISC"), banded(text, "51", "CARDINAL"),
        banded(text, "Route", "MISC"), banded(text, "66", "CARDINAL"),
    ]  # fmt: skip
    assert texts(text, join_names(text, found)) == [
        "Flight Level", "350", "Boeing Company 747", "Area 51", "Route", "66",
    ]  # fmt: skip


@pytest.mark.parametrize("label", ["PERSON", "GPE", "LOC", "NORP", "DATE", "MONEY"])
def test_a_number_never_joins_a_kind_of_name_that_carries_none(label: str) -> None:
    text = "Then Dana 3 arrived."
    found = [banded(text, "Dana", label), banded(text, "3", "CARDINAL")]
    assert join_names(text, found) == found


def test_spans_given_out_of_order_are_joined_as_if_in_order() -> None:
    text = "The Type 7A and the Bank of England."
    found = [
        banded(text, "England", "GPE"), banded(text, "7A", "CARDINAL"),
        banded(text, "Bank of", "ORG"), banded(text, "Type", "MISC"),
    ]  # fmt: skip
    assert shown(text, join_names(text, found)) == [
        ("Type 7A", "MISC", "low"),
        ("Bank of England", "GPE", "low"),
    ]


def test_a_name_left_open_after_of_is_closed_only_by_a_capitalised_word() -> None:
    text = "The Bank of america grew."
    found = [banded(text, "Bank of", "ORG"), banded(text, "america", "GPE")]
    assert join_names(text, found) == found


@pytest.mark.parametrize(
    "neighbours",
    ["(Acme)", '"Acme"', "Acme's", "Acme,", "Acme;", "Acme:", "Acme!", "Acme?", "Acme."],
)
def test_a_name_between_punctuation_still_stands_alone(neighbours: str) -> None:
    text = f"Acme grew. They said {neighbours} and left"
    result = propagate_names(text, [banded(text, "Acme", "ORG")])
    assert shown(text, result) == [("Acme", "ORG", "low"), ("Acme", "ORG", "low")]
    assert result[1][0].start == text.index("Acme", 5)


@pytest.mark.parametrize(
    "other", ["acme", "ACME", "Acmes", "Acme-X", "X-Acme", "Acme_1", "Acme2", "#Acme2", "Acme.io"]
)
def test_a_different_word_that_contains_the_name_is_not_the_name(other: str) -> None:
    text = f"Acme grew. Then {other} fell"
    assert len(propagate_names(text, [banded(text, "Acme", "ORG")])) == 1


def test_a_name_is_found_before_the_place_where_it_was_first_recognised() -> None:
    text = "King spoke first. Later William King left."
    result = propagate_names(text, [banded(text, "William King", "PERSON")])
    assert shown(text, result) == [("King", "PERSON", "low"), ("William King", "PERSON", "low")]


def test_particles_and_titles_inside_a_persons_name_are_not_spread() -> None:
    text = (
        "Vincent van Gogh met Sir Ian McKellen. The van left. Sir, he said, wait. "
        "Then Gogh and Ian and McKellen waved."
    )
    found = [banded(text, "Vincent van Gogh", "PERSON"), banded(text, "Sir Ian McKellen", "PERSON")]
    added = [item for item in propagate_names(text, found) if item not in found]
    assert texts(text, added) == ["Gogh", "Ian", "McKellen"]


def test_only_a_persons_name_spreads_word_by_word() -> None:
    text = "Hugo Boss opened. Boss sold suits. Later Hugo Boss closed."
    result = propagate_names(text, [banded(text, "Hugo Boss", "ORG")])
    assert texts(text, result) == ["Hugo Boss", "Hugo Boss"], "a company is not its last word"


def test_the_longer_of_two_names_claims_the_text_first() -> None:
    text = "The New York Times is in New York. New York Times staff like New York."
    found = [banded(text, "New York Times", "ORG"), (span_over(text, "New York", "GPE", 1), LOW)]
    result = propagate_names(text, found)
    assert shown(text, result) == [
        ("New York Times", "ORG", "low"), ("New York", "GPE", "low"),
        ("New York Times", "ORG", "low"), ("New York", "GPE", "low"),
    ]  # fmt: skip
    assert overlapping([span for span, _ in result]) == []


def test_names_in_other_alphabets_are_spread_like_any_other() -> None:
    text = "Zoë Müller came. Müller left; Zoë stayed. Élan grew, said Élan."
    found = [banded(text, "Zoë Müller", "PERSON"), banded(text, "Élan", "ORG")]
    added = [item for item in propagate_names(text, found) if item not in found]
    assert shown(text, added) == [
        ("Müller", "PERSON", "low"), ("Zoë", "PERSON", "low"), ("Élan", "ORG", "low"),
    ]  # fmt: skip


def candidates(text: str, *existing: Banded) -> list[str]:
    result = add_proper_nouns(text, list(existing))
    return [value for value, label, _ in shown(text, result) if label == "MISC"]


def test_capitalised_names_in_other_alphabets_are_candidates_without_their_possessive() -> None:
    text = "He drove to Élise Ünal's house in Ørsta, near Saint-Étienne."
    assert candidates(text) == ["Élise Ünal", "Ørsta", "Saint-Étienne"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('He asked "Amazon" twice.', ["Amazon"]),
        ("He asked (Google said no) twice.", ["Google"]),
        ("It failed! Microsoft left.", []),
        ("Did it fail? Microsoft left.", []),
        ("The winner: Microsoft.", []),
        ('He wrote: "Google won."', []),
    ],
)
def test_a_lone_capitalised_word_counts_only_where_no_sentence_begins(
    text: str, expected: list[str]
) -> None:
    assert candidates(text) == expected


def test_acronyms_are_candidates_but_a_run_of_capitals_and_single_letters_are_not() -> None:
    assert candidates("Then NATO and the EU met the UN, IMF AND WHO.") == [
        "NATO",
        "EU",
        "UN",
        "IMF",
    ]
    assert candidates("Then A met B and X in room C.") == []


def test_words_inside_back_quotes_are_code_not_a_run_of_names() -> None:
    assert candidates("Then run `Install Now` and `Make` there.") == ["Make"]


def test_an_empty_text_has_no_candidates() -> None:
    assert add_proper_nouns("", []) == []
    assert add_proper_nouns(" \n\n ", []) == []


def test_a_span_given_is_returned_even_where_no_candidate_is_found() -> None:
    text = "it rained on monday"
    found = [banded(text, "monday", "DATE", HIGH)]
    assert add_proper_nouns(text, found) == found


def test_a_possessive_inside_a_run_is_kept_as_one_candidate() -> None:
    """ "World's Fair" and "McDonald's Corporation" are one name, so the run is not cut at
    the possessive; the classifier sees the whole candidate and its context."""
    text = "Later they closed London's Heathrow Airport."
    assert candidates(text) == ["London's Heathrow Airport"]


def test_a_dotted_abbreviation_candidate_keeps_its_final_period() -> None:
    assert candidates("They left the U.S. and the U.K. for good.") == ["U.S.", "U.K."]


def test_a_bylined_title_does_not_overlap_a_span_a_rule_is_certain_of() -> None:
    text = "Acme Corp Buys Rival Firm\n\nBy Tom Brown\n\nThe deal closed."
    result = add_proper_nouns(text, [banded(text, "Acme Corp", "ORG", HIGH)])
    assert overlapping([span for span, _ in result]) == []
