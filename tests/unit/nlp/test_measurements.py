# ruff: noqa: RUF001
"""A number keeps its unit, and a range of numbers is two entities."""

import pytest

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import Banded, RawSpan
from docpipe.infrastructure.nlp.measurements import split_ranges, with_units

LOW, HIGH = NlpConfidence.LOW, NlpConfidence.HIGH
MINUS, DASH = "−", "–"


def spans(text: str, *found: tuple[str, str]) -> list[Banded]:
    return [
        (RawSpan(start=text.index(part), end=text.index(part) + len(part), label=label), LOW)
        for part, label in found
    ]


def texts(text: str, items: list[Banded]) -> list[tuple[str, str]]:
    return [(text[span.start : span.end], span.label) for span, _ in items]


@pytest.mark.parametrize(
    ("text", "number", "expected"),
    [
        ("An area of 12,248 sq mi)—larger than most.", "12,248", "12,248 sq mi"),
        ("It holds 5,670 cu mi of water.", "5,670", "5,670 cu mi"),
        (f"A minimum of {MINUS}19 °C in winter.", f"{MINUS}19", f"{MINUS}19 °C"),
        ("A maximum of 57°F in summer.", "57", "57°F"),
        ("It weighs 12 lb in total.", "12", "12 lb"),
        ("At an altitude of 1,795 m (5,889 ft) above the sea.", "1,795", "1,795 m"),
        ("It weighs 40 kg now.", "40", "40 kg"),
    ],
)
def test_a_number_takes_the_unit_that_follows_it(text: str, number: str, expected: str) -> None:
    assert texts(text, with_units(text, spans(text, (number, "CARDINAL")))) == [
        (expected, "QUANTITY")
    ]


def test_a_number_without_a_unit_and_a_date_are_left_alone() -> None:
    text = "In 1996 some 14 Californians met; 3 minutes later 5 square miles burned 9 km."
    found = spans(text, ("1996", "DATE"), ("14", "CARDINAL"), ("3", "CARDINAL"))
    assert with_units(text, found) == found


def test_a_span_swallowed_by_the_unit_is_dropped() -> None:
    text = "A maximum of 14 °C was seen."
    found = spans(text, ("14", "CARDINAL"), ("°C", "ORG"))
    assert texts(text, with_units(text, found)) == [("14 °C", "QUANTITY")]


@pytest.mark.parametrize(
    ("whole", "label", "expected"),
    [
        (f"22{DASH}23%", "PERCENT", ["22", "23%"]),
        (f"25{DASH}30 million years", "DATE", ["25", "30 million years"]),
        (f"$5{DASH}$7 million", "MONEY", ["$5", "$7 million"]),
        ("10-15%", "PERCENT", ["10", "15%"]),
        ("100 and 1000", "CARDINAL", ["100", "1000"]),
        ("5 to 7 km", "QUANTITY", ["5", "7 km"]),
        ("12 to 14 May 2025", "DATE", ["12 to 14 May 2025"]),
        ("Catch 22 and 23", "WORK_OF_ART", ["Catch 22 and 23"]),
        (f"12{DASH}14 May 2025", "DATE", [f"12{DASH}14 May 2025"]),
        ("2026-06-30", "DATE", ["2026-06-30"]),
        ("555-1234", "CARDINAL", ["555-1234"]),
        (f"Paris{DASH}Roubaix", "EVENT", [f"Paris{DASH}Roubaix"]),
    ],
)
def test_a_range_of_numbers_is_two_entities(whole: str, label: str, expected: list[str]) -> None:
    text = f"It was {whole} then."
    result = split_ranges(text, spans(text, (whole, label)))
    assert [part for part, _ in texts(text, result)] == expected
    assert {kind for _, kind in texts(text, result)} == {label}
