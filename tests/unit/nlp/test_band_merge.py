"""How model spans and ruler spans merge into one list with a confidence band."""

import itertools

import pytest

from docpipe.domain.enums import NlpConfidence
from docpipe.infrastructure.nlp.band_merge import RawSpan, merge_spans

HIGH, LOW, REVIEW = NlpConfidence.HIGH, NlpConfidence.LOW, NlpConfidence.REVIEW
Banded = tuple[RawSpan, NlpConfidence]


def span(start: int, end: int, label: str) -> RawSpan:
    return RawSpan(start=start, end=end, label=label)


def number(start: int, end: int) -> Banded:
    return (span(start, end, "CARDINAL"), LOW)


def test_model_only_span_is_low() -> None:
    assert merge_spans([span(0, 5, "PERSON")], []) == [(span(0, 5, "PERSON"), LOW)]


@pytest.mark.parametrize("band", [HIGH, REVIEW, LOW])
def test_ruler_only_span_keeps_the_rulers_band(band: NlpConfidence) -> None:
    assert merge_spans([], [(span(0, 5, "ORG"), band)]) == [(span(0, 5, "ORG"), band)]


def test_same_label_overlap_keeps_ruler_span_and_ruler_band() -> None:
    merged = merge_spans([span(0, 4, "ORG")], [(span(0, 9, "ORG"), HIGH)])
    assert merged == [(span(0, 9, "ORG"), HIGH)]


def test_different_label_overlap_is_review_with_the_ruler_span() -> None:
    merged = merge_spans([span(2, 9, "PERSON")], [(span(0, 9, "ORG"), HIGH)])
    assert merged == [(span(0, 9, "ORG"), REVIEW)]


def test_one_disagreeing_model_span_among_several_makes_it_review() -> None:
    model = [span(0, 3, "ORG"), span(4, 9, "GPE")]
    assert merge_spans(model, [(span(0, 9, "ORG"), HIGH)]) == [(span(0, 9, "ORG"), REVIEW)]


def test_touching_spans_do_not_overlap() -> None:
    merged = merge_spans([span(0, 5, "PERSON")], [(span(5, 9, "ORG"), HIGH)])
    assert merged == [(span(0, 5, "PERSON"), LOW), (span(5, 9, "ORG"), HIGH)]


def test_catch_all_number_alone_is_kept_low() -> None:
    assert merge_spans([], [number(3, 6)]) == [number(3, 6)]


def test_catch_all_never_overrides_a_model_span() -> None:
    merged = merge_spans([span(0, 12, "DATE")], [number(0, 2), number(8, 12)])
    assert merged == [(span(0, 12, "DATE"), LOW)]


def test_catch_all_does_not_make_a_model_span_review() -> None:
    merged = merge_spans([span(0, 4, "DATE")], [number(0, 4)])
    assert merged == [(span(0, 4, "DATE"), LOW)]


def test_catch_all_never_overrides_a_more_specific_ruler_span() -> None:
    ruler = [number(0, 3), (span(0, 11, "ADDRESS"), REVIEW)]
    assert merge_spans([], ruler) == [(span(0, 11, "ADDRESS"), REVIEW)]


def test_specific_ruler_span_with_same_extent_as_catch_all_wins() -> None:
    ruler = [number(0, 10), (span(0, 10, "DATE"), HIGH)]
    assert merge_spans([], ruler) == [(span(0, 10, "DATE"), HIGH)]


def test_longest_of_overlapping_specific_ruler_spans_wins() -> None:
    ruler = [(span(4, 13, "ORG"), HIGH), (span(0, 13, "ORG"), HIGH)]
    assert merge_spans([], ruler) == [(span(0, 13, "ORG"), HIGH)]


def test_equal_length_ruler_overlap_is_resolved_the_same_way_in_any_order() -> None:
    first, second = (span(0, 5, "ORG"), HIGH), (span(3, 8, "GPE"), HIGH)
    assert merge_spans([], [first, second]) == merge_spans([], [second, first]) == [first]


def test_high_band_cardinal_from_a_rule_is_not_treated_as_catch_all() -> None:
    merged = merge_spans([span(0, 4, "DATE")], [(span(0, 4, "CARDINAL"), HIGH)])
    assert merged == [(span(0, 4, "CARDINAL"), REVIEW)]


def test_output_is_sorted_and_has_no_overlaps() -> None:
    model = [span(30, 35, "GPE"), span(0, 5, "PERSON"), span(12, 20, "ORG")]
    ruler = [number(40, 42), (span(10, 20, "ORG"), HIGH), number(13, 15), number(2, 3)]
    merged = merge_spans(model, ruler)
    starts = [item.start for item, _ in merged]
    assert starts == sorted(starts) == [0, 10, 30, 40]
    assert all(a.end <= b.start for (a, _), (b, _) in itertools.pairwise(merged))


def test_empty_inputs_give_an_empty_list() -> None:
    assert merge_spans([], []) == []


def test_span_must_have_positive_length() -> None:
    with pytest.raises(ValueError):
        span(5, 5, "ORG")
