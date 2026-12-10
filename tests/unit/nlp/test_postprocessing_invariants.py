"""What every post-processing step keeps true, checked over many generated documents.

The example tests next to this file pin single cases. These pin the promises the steps
make to each other: a span always lies in the text, spans never overlap, a span a rule
is certain of is never touched by the steps that guess at names, and a step run a second
time has nothing left to do.
"""

from collections.abc import Callable, Sequence

import pytest

from docpipe.infrastructure.nlp.band_merge import Banded
from docpipe.infrastructure.nlp.measurements import split_ranges, with_units
from docpipe.infrastructure.nlp.name_joining import join_names
from docpipe.infrastructure.nlp.name_propagation import propagate_names
from docpipe.infrastructure.nlp.proper_nouns import add_proper_nouns
from docpipe.infrastructure.nlp.span_cleanup import clean_spans
from tests.support.nlp_extra import (
    LOW,
    banded,
    documents,
    in_order,
    lie_inside,
    overlapping,
    shown,
)

Step = Callable[[str, Sequence[Banded]], list[Banded]]
DOCUMENTS = documents(seed=20261210, count=600)
ONE_ENTITY_PER_SPAN = documents(seed=7, count=600, run_on=False)
NUMBER_STEPS: list[Step] = [with_units, split_ranges]
NAME_STEPS: list[Step] = [add_proper_nouns, join_names, propagate_names]
ALL_STEPS = NUMBER_STEPS + NAME_STEPS


def name_of(step: Step) -> str:
    return getattr(step, "__name__", "step")


def all_name_steps(text: str, spans: Sequence[Banded]) -> list[Banded]:
    """The name steps in the order the extractor runs them."""
    return propagate_names(text, join_names(text, add_proper_nouns(text, spans)))


@pytest.mark.parametrize("step", ALL_STEPS, ids=name_of)
def test_a_step_returns_spans_that_lie_inside_the_text(step: Step) -> None:
    for text, spans in DOCUMENTS:
        result = [span for span, _ in step(text, spans)]
        assert lie_inside(text, result), (text, shown(text, step(text, spans)))


@pytest.mark.parametrize("step", ALL_STEPS, ids=name_of)
def test_a_step_given_spans_that_do_not_overlap_returns_none_that_do(step: Step) -> None:
    for text, spans in DOCUMENTS:
        result = [span for span, _ in step(text, spans)]
        assert overlapping(result) == [], (text, shown(text, spans))


@pytest.mark.parametrize("step", NAME_STEPS, ids=name_of)
def test_a_name_step_returns_its_spans_in_reading_order(step: Step) -> None:
    for text, spans in DOCUMENTS:
        shuffled = list(reversed(spans))
        assert in_order([span for span, _ in step(text, shuffled)]), text


@pytest.mark.parametrize("step", [*NAME_STEPS, all_name_steps], ids=name_of)
def test_a_span_a_rule_is_certain_of_passes_a_name_step_unchanged(step: Step) -> None:
    """Only `low` spans are guesses. A `high` or `review` span came from a pattern a person
    wrote: growing it, joining it or dropping it would overrule that person silently."""
    for text, spans in DOCUMENTS:
        certain = [item for item in spans if item[1] is not LOW]
        result = step(text, spans)
        assert [item for item in result if item[1] is not LOW] == certain, (
            text,
            shown(text, spans),
            shown(text, result),
        )


@pytest.mark.parametrize("step", [*NAME_STEPS, all_name_steps], ids=name_of)
def test_whatever_a_name_step_adds_is_low_so_the_llm_decides_it(step: Step) -> None:
    for text, spans in DOCUMENTS:
        added = [item for item in step(text, spans) if item not in spans]
        assert all(band is LOW for _, band in added), (text, shown(text, added))


@pytest.mark.parametrize(
    "step", [with_units, split_ranges, join_names, propagate_names], ids=name_of
)
def test_a_step_applied_to_its_own_result_changes_nothing(step: Step) -> None:
    for text, spans in DOCUMENTS:
        once = step(text, spans)
        assert step(text, once) == once, (text, shown(text, spans), shown(text, once))


def test_adding_candidates_twice_is_the_same_as_once_when_no_names_were_found_before() -> None:
    for text, spans in DOCUMENTS:
        numbers = [item for item in spans if item[0].label in {"CARDINAL", "DATE", "MONEY"}]
        once = add_proper_nouns(text, numbers)
        assert add_proper_nouns(text, once) == once, (text, shown(text, once))


def test_adding_candidates_twice_is_the_same_as_once_beside_names_found_in_part() -> None:
    text = "They sailed past New South Wales Australia in spring."
    found = [banded(text, "Wales", "GPE"), banded(text, "Australia", "GPE")]
    once = add_proper_nouns(text, found)
    assert shown(text, once) == [
        ("New South", "MISC", "low"), ("Wales", "GPE", "low"), ("Australia", "GPE", "low"),
    ]  # fmt: skip
    assert add_proper_nouns(text, once) == once


def test_propagation_only_ever_adds_spans() -> None:
    for text, spans in DOCUMENTS:
        result = propagate_names(text, spans)
        assert all(item in result for item in spans), (text, shown(text, spans))


def test_a_propagated_span_repeats_the_text_and_label_of_a_name_found_before() -> None:
    """Propagation never invents a label: the added span is a name that is already there,
    or a word of a person's name."""
    for text, spans in DOCUMENTS:
        known = {(text[span.start : span.end], span.label) for span, _ in spans}
        words_of_people = {
            word
            for span, _ in spans
            if span.label == "PERSON"
            for word in text[span.start : span.end].split()
        }
        for span, _ in propagate_names(text, spans):
            value = text[span.start : span.end]
            assert (value, span.label) in known or (
                span.label == "PERSON" and value in words_of_people
            ), (text, value, span.label)


def test_joining_never_loses_a_character_that_was_covered() -> None:
    for text, spans in DOCUMENTS:
        before = {i for span, _ in spans for i in range(span.start, span.end)}
        after = {i for span, _ in join_names(text, spans) for i in range(span.start, span.end)}
        assert before <= after, (text, shown(text, spans))


def test_splitting_a_range_never_covers_a_character_that_was_not_covered() -> None:
    for text, spans in DOCUMENTS:
        before = {i for span, _ in spans for i in range(span.start, span.end)}
        result = split_ranges(text, spans)
        after = {i for span, _ in result for i in range(span.start, span.end)}
        assert after <= before and len(result) >= len(spans), (text, shown(text, result))


def test_a_number_keeps_its_band_when_it_takes_its_unit_or_is_split() -> None:
    for text, spans in DOCUMENTS:
        for step in NUMBER_STEPS:
            for span, band in step(text, spans):
                sources = [b for s, b in spans if s.start <= span.start < s.end]
                assert band in sources, (text, shown(text, spans), shown(text, [(span, band)]))


def test_cleaned_model_spans_lie_inside_the_text_apart_and_in_the_order_given() -> None:
    for text, spans in DOCUMENTS:
        cleaned = clean_spans(text, [span for span, _ in spans])
        assert lie_inside(text, cleaned) and overlapping(cleaned) == [], text
        assert in_order(cleaned), text


def test_a_cleaned_span_never_holds_a_line_break_or_a_dash_that_separates() -> None:
    for text, spans in DOCUMENTS:
        for span in clean_spans(text, [span for span, _ in spans]):
            value = text[span.start : span.end]
            assert "\n" not in value and " \u2014 " not in value and "--" not in value, (
                text,
                value,
            )


def test_cleaning_never_reaches_outside_the_span_it_was_given() -> None:
    for text, spans in DOCUMENTS:
        for span, _ in spans:
            for piece in clean_spans(text, [span]):
                assert span.start <= piece.start < piece.end <= span.end, (text, span, piece)


def test_cleaning_spans_that_are_already_clean_changes_nothing() -> None:
    """Holds for a span over one entity. A span that ran on over a comma is split after it
    is trimmed, so its pieces can still be trimmed further: see the report of surprises."""
    for text, spans in ONE_ENTITY_PER_SPAN:
        once = clean_spans(text, [span for span, _ in spans])
        assert clean_spans(text, once) == once, (text, once)


@pytest.mark.parametrize("step", ALL_STEPS, ids=name_of)
def test_a_step_given_no_spans_and_no_text_returns_nothing(step: Step) -> None:
    assert step("", []) == []
    assert clean_spans("", []) == []
