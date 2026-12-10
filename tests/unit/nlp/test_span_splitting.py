# ruff: noqa: RUF001
"""Each splitting function on its own: when one span is two entities, and when it is not.

The annotation guidelines say a range is two entities, a date takes its whole expression,
and the longest name wins. A splitter that fires too eagerly breaks the last two, so most
cases here are the ones that must stay whole.
"""

import itertools
from collections.abc import Callable

import pytest

from docpipe.infrastructure.nlp.band_merge import RawSpan
from docpipe.infrastructure.nlp.span_splitting import (
    split_at_open_parenthesis,
    split_at_spaced_dash,
    split_name_and_year,
    split_places,
    split_time_range,
    split_year_range,
)
from tests.support.nlp_extra import labelled, span_over

Splitter = Callable[[str, RawSpan], list[RawSpan]]
EVERY_SPLITTER: list[Splitter] = [
    split_year_range, split_time_range, split_name_and_year, split_places,
    split_at_open_parenthesis, split_at_spaced_dash,
]  # fmt: skip
EM, EN = "—", "–"


def pieces(function: Splitter, raw: str, label: str, whole: str | None = None) -> list[str]:
    document = whole or f"It was {raw} then"
    return [
        text for text, _ in labelled(document, function(document, span_over(document, raw, label)))
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1887  to  1889", ["1887", "1889"]),
        ("1887 or 1889", ["1887", "1889"]),
        ("1887-1889", ["1887-1889"]),
        ("1887 to 89", ["1887 to 89"]),
        ("from 1887 to 1889", ["from 1887 to 1889"]),
        ("1887 to 1889 AD", ["1887 to 1889 AD"]),
        ("1887 through 1889", ["1887 through 1889"]),
        ("May 1887 to June 1889", ["May 1887 to June 1889"]),
    ],
)
def test_only_two_bare_years_joined_by_a_word_are_a_year_range(
    raw: str, expected: list[str]
) -> None:
    assert pieces(split_year_range, raw, "DATE") == expected


@pytest.mark.parametrize("label", ["CARDINAL", "QUANTITY", "MONEY", "EVENT"])
def test_two_numbers_that_are_not_a_date_are_not_a_year_range(label: str) -> None:
    assert pieces(split_year_range, "1887 to 1889", label) == ["1887 to 1889"]


def test_both_years_of_a_range_are_dates_at_their_own_positions() -> None:
    text = "From 1887  and  1889 onwards, not 1887."
    result = split_year_range(text, span_over(text, "1887  and  1889", "DATE"))
    assert [(span.start, span.end, span.label) for span in result] == [
        (5, 9, "DATE"),
        (16, 20, "DATE"),
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("9am to 5pm", ["9am", "5pm"]),
        ("9 am until 5 pm", ["9 am", "5 pm"]),
        ("9:00 and 17:30", ["9:00", "17:30"]),
        ("2:00 PM TO 4:00 PM EST", ["2:00 PM", "4:00 PM EST"]),
        ("9 to 5", ["9 to 5"]),  # no colon and no am/pm: hours, shifts, a film title
        ("10:15 to noon", ["10:15 to noon"]),
        ("two to three hours", ["two to three hours"]),
        ("9:00", ["9:00"]),
    ],
)
def test_two_clock_times_are_two_times_and_a_duration_is_one(raw: str, expected: list[str]) -> None:
    assert pieces(split_time_range, raw, "TIME") == expected


def test_a_clock_range_in_a_span_that_is_not_a_time_is_left_alone() -> None:
    for label in ("DATE", "CARDINAL", "EVENT"):
        assert pieces(split_time_range, "9:00 to 17:30", label) == ["9:00 to 17:30"]


@pytest.mark.parametrize(
    ("raw", "label", "expected"),
    [
        ("Olympics in 2012", "EVENT", [("Olympics", "EVENT"), ("2012", "DATE")]),
        ("Expo of the 1990s", "EVENT", [("Expo", "EVENT"), ("1990s", "DATE")]),
        ("Summer of 1969", "WORK_OF_ART", [("Summer of 1969", "WORK_OF_ART")]),
        ("Summer of 69", "EVENT", [("Summer of 69", "EVENT")]),
        ("Expo of 12345", "EVENT", [("Expo of 12345", "EVENT")]),
        ("Blade Runner 2049", "PRODUCT", [("Blade Runner 2049", "PRODUCT")]),
        ("Treaty of Paris", "EVENT", [("Treaty of Paris", "EVENT")]),
        ("Battle of 1066 Hill", "EVENT", [("Battle of 1066 Hill", "EVENT")]),
    ],
)
def test_a_name_ending_in_of_or_in_a_year_is_the_name_and_a_date(
    raw: str, label: str, expected: list[tuple[str, str]]
) -> None:
    document = f"After the {raw} it ended"
    result = split_name_and_year(document, span_over(document, raw, label))
    assert labelled(document, result) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Paris, France", ["Paris", "France"]),
        ("St. Louis, Missouri", ["St. Louis", "Missouri"]),
        ("São Paulo, Brasil", ["São Paulo", "Brasil"]),
        ("Portland, OR", ["Portland, OR"]),  # an abbreviation after the comma is one name
        ("Washington, D.C.", ["Washington, D.C."]),
        ("Paris, france", ["Paris, france"]),
        ("Paris,France", ["Paris,France"]),
        ("Paris, France, Europe", ["Paris, France, Europe"]),
        ("Paris", ["Paris"]),
    ],
)
def test_a_place_and_the_place_it_lies_in_are_two_places(raw: str, expected: list[str]) -> None:
    for label in ("GPE", "LOC", "FAC"):
        assert pieces(split_places, raw, label) == expected


@pytest.mark.parametrize("label", ["PERSON", "ORG", "EVENT", "WORK_OF_ART"])
def test_a_comma_in_a_name_that_is_not_a_place_does_not_split_it(label: str) -> None:
    for name in ["Smith, John", "Crosby, Stills", "Lions, Tigers"]:
        assert pieces(split_places, name, label) == [name]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Łódź, Polska", ["Łódź", "Polska"]), ("Lyon, Île-de-France", ["Lyon", "Île-de-France"])],
)
def test_a_place_pair_is_split_in_any_alphabet(raw: str, expected: list[str]) -> None:
    assert pieces(split_places, raw, "GPE") == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tagus ( Tejo", ["Tagus", "Tejo"]),
        ("Tejo) and Douro", ["Tejo", "and Douro"]),
        ("(Tejo", ["Tejo"]),
        ("Tejo)", ["Tejo"]),
        ("Acme (UK) Ltd", ["Acme (UK) Ltd"]),
        ("(UK)", ["(UK)"]),
        ("Tagus", ["Tagus"]),
    ],
)
def test_half_a_pair_of_parentheses_ends_a_span(raw: str, expected: list[str]) -> None:
    assert pieces(split_at_open_parenthesis, raw, "LOC", f"x {raw} y") == expected


def test_a_span_that_is_only_a_parenthesis_yields_nothing() -> None:
    assert split_at_open_parenthesis("a ( b", RawSpan(start=2, end=3, label="ORG")) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (f"Alpha {EM} Beta {EN} Gamma", ["Alpha", "Beta", "Gamma"]),
        ("Alpha -- Beta", ["Alpha", "Beta"]),
        ("Alpha---Beta", ["Alpha", "Beta"]),
        ("Alpha\r\nBeta", ["Alpha", "Beta"]),
        ("Alpha \n\n  Beta", ["Alpha", "Beta"]),
        ("Alpha`Beta", ["Alpha", "Beta"]),
        (f"Paris{EN}Roubaix", [f"Paris{EN}Roubaix"]),  # an unspaced dash joins a name
        (f"Alpha{EM}Beta", [f"Alpha{EM}Beta"]),
        ("Alpha - Beta", ["Alpha - Beta"]),  # a spaced hyphen may be part of a name
        ("well-known", ["well-known"]),
        ("Alpha Beta", ["Alpha Beta"]),
    ],
)
def test_a_span_is_cut_at_every_separator_inside_it(raw: str, expected: list[str]) -> None:
    assert pieces(split_at_spaced_dash, raw, "ORG", f"x {raw} y") == expected


def test_a_separator_outside_the_span_does_not_cut_it() -> None:
    text = f"Alpha {EM} Beta Gamma {EM} Delta"
    assert pieces(split_at_spaced_dash, "Beta Gamma", "ORG", text) == ["Beta Gamma"]


def test_a_separator_at_the_edge_of_a_span_leaves_no_empty_piece() -> None:
    text = "--Alpha--"
    result = split_at_spaced_dash(text, RawSpan(start=0, end=len(text), label="ORG"))
    assert labelled(text, result) == [("Alpha", "ORG")]
    assert split_at_spaced_dash("a -- b", RawSpan(start=1, end=5, label="ORG")) == []


@pytest.mark.parametrize("function", EVERY_SPLITTER, ids=lambda f: str(f.__name__))
def test_pieces_lie_inside_the_span_in_order_and_apart(function: Splitter) -> None:
    text = (
        f"1887 to 1889 (Tejo {EM} Paris, France) 9am to 5pm -- Expo of 1990 `x` Bay, Nago\n"
        "2:00 p.m. to 4:00 p.m. Olympics in 2012, Lyon"
    )
    for start in range(len(text)):
        for end in range(start + 1, min(len(text), start + 30) + 1):
            for label in ("DATE", "TIME", "GPE", "EVENT"):
                span = RawSpan(start=start, end=end, label=label)
                result = function(text, span)
                assert all(span.start <= p.start < p.end <= span.end for p in result), span
                assert all(a.end <= b.start for a, b in itertools.pairwise(result)), span


@pytest.mark.parametrize("function", EVERY_SPLITTER, ids=lambda f: str(f.__name__))
def test_a_span_with_nothing_to_split_comes_back_as_itself(function: Splitter) -> None:
    text = "Zoë Müller met 京都 officials at 1600 Pennsylvania Avenue."
    for raw, label in [("Zoë Müller", "PERSON"), ("京都", "GPE"), ("1600", "DATE")]:
        span = span_over(text, raw, label)
        assert function(text, span) == [span]
