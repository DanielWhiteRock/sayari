"""The rules of merging model spans with rule spans, checked over many generated inputs.

Model spans never overlap each other (spaCy guarantees it); rule spans overlap freely,
because the ruler keeps every match.
"""

import random

import pytest

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import (
    CATCH_ALL_LABEL,
    Banded,
    RawSpan,
    is_catch_all,
    longest_first,
    merge_spans,
)
from tests.support.nlp_extra import in_order, overlapping

HIGH, LOW, REVIEW = NlpConfidence.HIGH, NlpConfidence.LOW, NlpConfidence.REVIEW
LABELS = ["PERSON", "ORG", "DATE", "MONEY", "ADDRESS", CATCH_ALL_LABEL]
LENGTH = 60
Case = tuple[list[RawSpan], list[Banded]]


def case(rng: random.Random) -> Case:
    model: list[RawSpan] = []
    position = rng.randint(0, 6)
    while position < LENGTH - 1:
        end = rng.randint(position + 1, min(LENGTH, position + 9))
        model.append(RawSpan(start=position, end=end, label=rng.choice(LABELS)))
        position = end + rng.randint(0, 8)
    ruler: dict[tuple[int, int, str], Banded] = {}
    for _ in range(rng.randint(0, 10)):
        start = rng.randint(0, LENGTH - 2)
        end = rng.randint(start + 1, min(LENGTH, start + 12))
        label = rng.choice(LABELS)
        ruler[(start, end, label)] = (
            RawSpan(start=start, end=end, label=label),
            rng.choice([HIGH, REVIEW, LOW]),
        )
    return model, list(ruler.values())


def cases(count: int = 1500) -> list[Case]:
    rng = random.Random(1210)
    return [case(rng) for _ in range(count)]


CASES = cases()


def specific(ruler: list[Banded]) -> list[Banded]:
    return [item for item in ruler if not is_catch_all(item)]


def test_merged_spans_are_in_reading_order_and_never_overlap() -> None:
    for model, ruler in CASES:
        merged = [span for span, _ in merge_spans(model, ruler)]
        assert in_order(merged) and overlapping(merged) == [], (model, ruler)


def test_the_result_does_not_depend_on_the_order_the_spans_arrive_in() -> None:
    rng = random.Random(3)
    for model, ruler in CASES:
        expected = merge_spans(model, ruler)
        shuffled_model, shuffled_ruler = list(model), list(ruler)
        rng.shuffle(shuffled_model)
        rng.shuffle(shuffled_ruler)
        assert merge_spans(shuffled_model, shuffled_ruler) == expected, (model, ruler)


def test_merging_never_invents_or_reshapes_a_span() -> None:
    for model, ruler in CASES:
        given = set(model) | {span for span, _ in ruler}
        assert {span for span, _ in merge_spans(model, ruler)} <= given, (model, ruler)


def test_a_model_span_is_dropped_only_where_a_specific_rule_span_takes_its_place() -> None:
    for model, ruler in CASES:
        merged = merge_spans(model, ruler)
        kept_rules = [span for span, _ in merged if span in {s for s, _ in specific(ruler)}]
        for span in model:
            replaced = any(span.overlaps(rule) for rule in kept_rules)
            assert replaced or (span, LOW) in merged, (span, model, ruler, merged)


def test_a_specific_rule_span_loses_only_to_a_rule_span_at_least_as_long() -> None:
    for model, ruler in CASES:
        merged = [span for span, _ in merge_spans(model, ruler)]
        for span, _ in specific(ruler):
            if span in merged:
                continue
            winners = [
                other
                for other, _ in specific(ruler)
                if other in merged and other.overlaps(span) and other.length >= span.length
            ]
            assert winners, (span, model, ruler, merged)


def test_a_rule_span_is_review_exactly_when_the_model_disagrees_about_its_label() -> None:
    """The band a person gave a pattern is kept, unless the statistical model saw something
    else in the same place: then a person should look, whatever the pattern said."""
    for model, ruler in CASES:
        merged = dict(merge_spans(model, ruler))
        for span, band in specific(ruler):
            if span not in merged or span in model:
                continue
            disagrees = any(span.overlaps(other) and other.label != span.label for other in model)
            assert merged[span] is (REVIEW if disagrees else band), (span, band, model, ruler)


def test_only_a_rule_marked_high_can_produce_a_high_span() -> None:
    for model, ruler in CASES:
        certain = {span for span, band in ruler if band is HIGH}
        for span, band in merge_spans(model, ruler):
            assert band is not HIGH or span in certain, (span, model, ruler)


def test_every_number_the_catch_all_saw_ends_up_inside_some_token() -> None:
    """With catch-all matches that do not overlap each other, as one-token rules give."""
    for model, ruler in CASES:
        numbers = [item[0] for item in ruler if is_catch_all(item)]
        if overlapping(numbers):
            continue
        merged = [span for span, _ in merge_spans(model, ruler)]
        for number in numbers:
            assert any(number.overlaps(kept) for kept in merged), (number, model, ruler)


def test_a_number_is_not_lost_when_a_longer_catch_all_match_over_it_is_dropped() -> None:
    date = RawSpan(start=0, end=2, label="DATE")  # the model reads "12" of "12 000" as a date
    spaced = (RawSpan(start=0, end=6, label=CATCH_ALL_LABEL), LOW)  # a rule for "12 000"
    digits = (RawSpan(start=3, end=6, label=CATCH_ALL_LABEL), LOW)  # the every-number rule
    merged = merge_spans([date], [spaced, digits])
    assert merged == [(date, LOW), digits], "every number becomes a token"


def test_a_catch_all_number_never_displaces_or_downgrades_anything() -> None:
    for model, ruler in CASES:
        without = merge_spans(model, specific(ruler))
        merged = merge_spans(model, ruler)
        assert [item for item in merged if item in without] == without, (model, ruler)
        assert all(is_catch_all(item) for item in merged if item not in without), (model, ruler)


def test_merging_a_merged_result_with_no_rules_keeps_every_span() -> None:
    for model, ruler in CASES:
        merged = [span for span, _ in merge_spans(model, ruler)]
        assert [span for span, _ in merge_spans(merged, [])] == merged


def test_longest_first_prefers_length_then_position_then_label() -> None:
    long = (RawSpan(start=4, end=14, label="ORG"), LOW)
    early = (RawSpan(start=0, end=5, label="ORG"), HIGH)
    late_a = (RawSpan(start=20, end=25, label="DATE"), HIGH)
    late_b = (RawSpan(start=20, end=25, label="MONEY"), REVIEW)
    assert longest_first([early, late_b, long, late_a]) == [long, late_a]
    assert longest_first([late_b, early]) == [early, late_b]


@pytest.mark.parametrize(
    ("label", "band", "expected"),
    [
        ("CARDINAL", LOW, True),
        ("CARDINAL", HIGH, False),
        ("CARDINAL", REVIEW, False),
        ("QUANTITY", LOW, False),
        ("DATE", LOW, False),
    ],
)
def test_only_a_low_cardinal_is_the_catch_all(
    label: str, band: NlpConfidence, expected: bool
) -> None:
    assert is_catch_all((RawSpan(start=0, end=2, label=label), band)) is expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 5), (5, 9), False),
        ((0, 5), (4, 9), True),
        ((2, 3), (0, 9), True),
        ((0, 9), (2, 3), True),
        ((7, 9), (0, 7), False),
        ((3, 4), (3, 4), True),
    ],
)
def test_overlap_means_sharing_a_character_and_is_symmetric(
    first: tuple[int, int], second: tuple[int, int], expected: bool
) -> None:
    a = RawSpan(start=first[0], end=first[1], label="ORG")
    b = RawSpan(start=second[0], end=second[1], label="GPE")
    assert a.overlaps(b) is expected and b.overlaps(a) is expected


@pytest.mark.parametrize(("start", "end"), [(-1, 3), (4, 4), (5, 2), (0, 0)])
def test_a_span_with_a_negative_start_or_no_length_cannot_be_built(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        RawSpan(start=start, end=end, label="ORG")


def test_a_span_cannot_be_changed_after_it_is_built() -> None:
    span = RawSpan(start=0, end=4, label="ORG")
    with pytest.raises(ValueError):
        span.end = 9  # type: ignore[misc]
    assert span.length == 4
