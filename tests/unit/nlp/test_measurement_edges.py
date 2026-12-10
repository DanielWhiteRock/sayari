# ruff: noqa: RUF001
"""Units and ranges at their edges: what counts as a unit, and which ranges stay whole."""

import pytest

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.measurements import split_ranges, with_units
from tests.support.nlp_extra import HIGH, LOW, REVIEW, banded, shown

DASH = "–"


def grown(text: str, number: str, label: str = "CARDINAL") -> list[tuple[str, str, str]]:
    return shown(text, with_units(text, [banded(text, number, label)]))


@pytest.mark.parametrize(
    ("text", "number", "expected"),
    [
        ("It ran 5 mi.", "5", "5 mi"),  # the sentence period is not part of the unit
        ("It ran 5 mi", "5", "5 mi"),  # the unit ends the text
        ("It is 5m long.", "5", "5m"),
        ("About 5 sq. ft of floor.", "5", "5 sq. ft"),
        ("It weighs 5 lbs. today", "5", "5 lbs"),
        ("It reached 30 °C.", "30", "30 °C"),
        ("It reached 86° F outside.", "86", "86° F"),
    ],
)
def test_a_unit_is_taken_up_to_but_not_past_its_last_letter(
    text: str, number: str, expected: str
) -> None:
    assert grown(text, number) == [(expected, "QUANTITY", "low")]


@pytest.mark.parametrize(
    "text",
    [
        "It ran 5 miles today.",  # a longer word that begins like a unit
        "It took 3 minutes.",
        "It cost 3 M in total.",  # units are lower case; "M" is millions
        "It was 5  kg apart.",  # two spaces: not written as a measurement
        "It had 5 items.",
        "He was ft 5 that day.",  # a unit before the number is something else
    ],
)
def test_a_number_followed_by_something_that_is_not_a_unit_stays_a_number(text: str) -> None:
    number = next(word for word in text.split() if word.isdigit())
    assert grown(text, number) == [(number, "CARDINAL", "low")]


def test_a_number_written_as_a_word_does_not_take_a_unit() -> None:
    assert grown("It was twelve km away.", "twelve") == [("twelve", "CARDINAL", "low")]


@pytest.mark.parametrize("label", ["DATE", "MONEY", "PERCENT", "TIME", "ORDINAL", "PERSON"])
def test_only_a_bare_number_or_a_quantity_takes_a_unit(label: str) -> None:
    assert grown("In 1996 km were added.", "1996", label) == [("1996", label, "low")]


def test_a_quantity_the_model_cut_short_is_completed() -> None:
    assert grown("It is 5 sq ft wide.", "5 sq", "QUANTITY") == [("5 sq", "QUANTITY", "low")]
    assert grown("It is 5 kg heavy.", "5", "QUANTITY") == [("5 kg", "QUANTITY", "low")]


@pytest.mark.parametrize("band", [HIGH, REVIEW, LOW])
def test_a_number_keeps_its_band_when_it_becomes_a_quantity(band: NlpConfidence) -> None:
    text = "Paid for 5 kg."
    result = with_units(text, [banded(text, "5", "CARDINAL", band)])
    assert shown(text, result) == [("5 kg", "QUANTITY", band.value)]


def test_each_number_takes_its_own_unit_and_other_spans_keep_their_place() -> None:
    text = "Acme shipped 5 kg and 12 oz to Lima, then 7 more."
    found = [
        banded(text, "Acme", "ORG", HIGH), banded(text, "5", "CARDINAL"),
        banded(text, "12", "CARDINAL"), banded(text, "Lima", "GPE"), banded(text, "7", "CARDINAL"),
    ]  # fmt: skip
    assert shown(text, with_units(text, found)) == [
        ("Acme", "ORG", "high"), ("5 kg", "QUANTITY", "low"), ("12 oz", "QUANTITY", "low"),
        ("Lima", "GPE", "low"), ("7", "CARDINAL", "low"),
    ]  # fmt: skip


def test_only_a_span_wholly_inside_the_grown_quantity_is_dropped() -> None:
    text = "It is 5 kg heavy."
    found = [banded(text, "5", "CARDINAL"), banded(text, "kg", "ORG"), banded(text, "heavy", "ORG")]
    assert shown(text, with_units(text, found)) == [
        ("5 kg", "QUANTITY", "low"),
        ("heavy", "ORG", "low"),
    ]


@pytest.mark.parametrize("unit", ["km²", "km2", "m³", "m2"])
def test_a_squared_or_cubed_unit_belongs_to_the_quantity(unit: str) -> None:
    text = f"An area of 5 {unit} burned."
    assert grown(text, "5") == [(f"5 {unit}", "QUANTITY", "low")]


def test_a_quantity_does_not_cross_a_line_break() -> None:
    text = "Rows: 5\nkg is the unit used."
    assert grown(text, "5") == [("5", "CARDINAL", "low")]


def split(whole: str, label: str) -> list[str]:
    text = f"It was {whole} then."
    return [part for part, _, _ in shown(text, split_ranges(text, [banded(text, whole, label)]))]


@pytest.mark.parametrize(
    ("whole", "label", "expected"),
    [
        ("$5 to $7", "MONEY", ["$5", "$7"]),
        (f"€5{DASH}€7", "MONEY", ["€5", "€7"]),
        ("1,000 to 2,000", "CARDINAL", ["1,000", "2,000"]),
        ("1.5 or 2.5%", "PERCENT", ["1.5", "2.5%"]),
        ("5 - 7 km", "QUANTITY", ["5", "7 km"]),
        (f"5{DASH}7", "CARDINAL", ["5", "7"]),
        (f"2019{DASH}2021", "DATE", ["2019", "2021"]),
    ],
)
def test_two_numbers_joined_by_a_dash_or_a_range_word_are_two_entities(
    whole: str, label: str, expected: list[str]
) -> None:
    assert split(whole, label) == expected


@pytest.mark.parametrize(
    ("whole", "label"),
    [
        ("5-7", "CARDINAL"),  # a plain hyphen between bare numbers: a score, a code, a phone
        ("2019-2021", "DATE"),  # may be an identifier or part of an ISO date
        ("5 to seven", "CARDINAL"),
        ("five to 7", "CARDINAL"),
        ("3 and a half", "CARDINAL"),
        ("10 to the 5", "CARDINAL"),
        ("June 5 to 7", "DATE"),
        ("5 to 7 June", "DATE"),
        ("5 to 7", "ORDINAL"),
        ("5 to 7", "TIME"),
        ("5 to 7", "PRODUCT"),
    ],
)
def test_a_span_that_is_not_plainly_two_numbers_stays_whole(whole: str, label: str) -> None:
    assert split(whole, label) == [whole]


@pytest.mark.parametrize("band", [HIGH, REVIEW, LOW])
def test_both_parts_of_a_range_keep_the_label_and_band_of_the_whole(band: NlpConfidence) -> None:
    text = "Up 10-15% this year."
    result = split_ranges(text, [banded(text, "10-15%", "PERCENT", band)])
    assert shown(text, result) == [("10", "PERCENT", band.value), ("15%", "PERCENT", band.value)]


def test_the_parts_of_a_range_sit_at_their_own_positions_in_the_document() -> None:
    text = "From 5 to 7 km, not 5 or 7."
    result = split_ranges(text, [banded(text, "5 to 7 km", "QUANTITY")])
    assert [(span.start, span.end) for span, _ in result] == [(5, 6), (10, 14)]


def test_spans_around_a_range_are_untouched_and_order_is_kept() -> None:
    text = "Acme grew 22 to 23% in 2024 and 5-7 times."
    found = [
        banded(text, "Acme", "ORG", HIGH), banded(text, "22 to 23%", "PERCENT"),
        banded(text, "2024", "DATE"), banded(text, "5-7", "CARDINAL"),
    ]  # fmt: skip
    assert [value for value, _, _ in shown(text, split_ranges(text, found))] == [
        "Acme", "22", "23%", "2024", "5-7",
    ]  # fmt: skip
