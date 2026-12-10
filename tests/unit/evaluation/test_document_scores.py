"""The end-to-end score of one processed document, worked out by hand."""

import pytest

from docpipe.application.evaluation.end_to_end import (
    DocumentScore,
    FinalToken,
    score_document,
    total,
)
from tests.support.evaluation import TEXT, extraction_case


def token(
    position: int, label: str | None, status: str = "classified", nlp_type: str = "ORG"
) -> FinalToken:
    start = position * 6
    return FinalToken(
        text=TEXT[start : start + 5], char_start=start, char_end=start + 5, classification=label,
        nlp_entity_type=nlp_type, status=status, tier=1,
    )  # fmt: skip


def counts(score: DocumentScore) -> tuple[int, int, int, int, int]:
    return (score.expected, score.found_spans, score.right_labels, score.unexpected, score.missed)


def test_a_document_with_every_entity_found_and_labelled_scores_one_everywhere() -> None:
    case = extraction_case(range(3), "PERSON")
    score = score_document("doc", case, [token(p, "PERSON") for p in range(3)])
    assert counts(score) == (3, 3, 3, 0, 0) and score.errors == []
    assert (score.span_f1, score.label_accuracy, score.strict_f1) == (1.0, 1.0, 1.0)


def test_a_document_with_no_tokens_misses_everything() -> None:
    score = score_document("doc", extraction_case(range(3)), [])
    assert counts(score) == (3, 0, 0, 0, 3)
    assert (score.span_f1, score.strict_f1) == (0.0, 0.0)
    assert score.label_accuracy == 1.0, "no span was found, so no label was wrong"
    assert [error["kind"] for error in score.errors] == ["missed"] * 3


def test_strict_f1_charges_a_wrong_label_as_a_miss_and_a_false_find() -> None:
    # expected 5. found spans 4, of which 3 labelled right; 1 unexpected; 1 missed.
    # span F1 = 2*4 / (2*4 + 1 + 1) = 0.8.  strict: TP 3, FP 1+1, FN 1+1 -> 6 / 10 = 0.6
    case = extraction_case(range(5), "PERSON")
    tokens = [token(0, "PERSON"), token(1, "PERSON"), token(2, "PERSON"), token(3, "GPE"),
              token(8, "PERSON")]  # fmt: skip
    score = score_document("doc", case, tokens)
    assert counts(score) == (5, 4, 3, 1, 1)
    assert score.span_f1 == pytest.approx(0.8)
    assert score.label_accuracy == pytest.approx(0.75)
    assert score.strict_f1 == pytest.approx(0.6)


def test_each_error_says_what_was_expected_what_was_got_and_where() -> None:
    case = extraction_case([0, 1], "PERSON")
    score = score_document("doc", case, [token(0, "COMPANY"), token(4, "MONEY")])
    assert score.errors == [
        {"kind": "wrong_label", "text": "Alpha", "expected": "PERSON", "got": "ORG", "at": 0},
        {"kind": "unexpected", "text": "Echoe", "got": "MONEY", "at": 24},
        {"kind": "missed", "text": "Bravo", "expected": "PERSON", "at": 6},
    ]


def test_the_final_label_is_what_counts_not_the_label_nlp_gave() -> None:
    case = extraction_case([0, 1], "PERSON")
    tokens = [token(0, "PERSON", nlp_type="ORG"), token(1, "COMPANY", nlp_type="PERSON")]
    assert score_document("doc", case, tokens).right_labels == 1


@pytest.mark.parametrize(
    ("label", "right"),
    [("COMPANY", 1), ("ORG", 1), ("PERSON", 0), ("UNKNOWN", 0), (None, 0)],
)
def test_the_pipelines_company_is_the_golden_sets_org(label: str | None, right: int) -> None:
    score = score_document("doc", extraction_case([0], "ORG"), [token(0, label)])
    assert (score.found_spans, score.right_labels) == (1, right)


def test_review_and_rejection_are_counted_apart_from_the_score() -> None:
    case = extraction_case(range(3), "PERSON")
    tokens = [
        token(0, "PERSON", "needs_review"), token(1, "UNKNOWN", "needs_review"),
        token(2, "NOT_ENTITY"), token(6, "NOT_ENTITY", "needs_review"), token(7, None, "failed"),
    ]  # fmt: skip
    score = score_document("doc", case, tokens)
    assert (score.needs_review, score.rejected) == (3, 2)
    assert counts(score) == (3, 2, 1, 1, 1), "a rejected candidate is no find; a failed one is"


def test_rejecting_a_real_entity_is_a_miss_and_rejecting_noise_costs_nothing() -> None:
    case = extraction_case([0], "PERSON")
    wrongly = score_document("doc", case, [token(0, "NOT_ENTITY")])
    rightly = score_document("doc", case, [token(0, "PERSON"), token(5, "NOT_ENTITY")])
    assert (wrongly.missed, wrongly.strict_f1) == (1, 0.0)
    assert (rightly.unexpected, rightly.strict_f1) == (0, 1.0)


def test_the_total_pools_counts_so_a_long_document_weighs_more_than_a_short_one() -> None:
    short = score_document("short", extraction_case([0], "PERSON"), [token(0, "PERSON")])
    long = score_document("long", extraction_case(range(1, 10), "PERSON"), [token(1, "PERSON")])
    pooled = total([short, long])
    assert counts(pooled) == (10, 2, 2, 0, 8) and pooled.errors == []
    assert pooled.strict_f1 == pytest.approx(4 / 12), "not the mean of 1.0 and 0.2"
    assert (short.strict_f1 + long.strict_f1) / 2 == pytest.approx(0.6)


def test_the_total_adds_review_and_rejection_counts_too() -> None:
    case = extraction_case([0], "PERSON")
    first = score_document("a", case, [token(0, "PERSON", "needs_review"), token(3, "NOT_ENTITY")])
    second = score_document("b", case, [token(0, "UNKNOWN", "needs_review")])
    pooled = total([first, second])
    assert (pooled.needs_review, pooled.rejected, pooled.document) == (2, 1, "TOTAL")
