"""Scoring the final tokens of a processed document against its golden entities."""

import pytest

from docpipe.application.evaluation.end_to_end import FinalToken, score_document, total
from tests.support.evaluation import extraction_case
from tests.unit.evaluation.test_scorers import with_expected


def token(position: int, label: str | None, status: str = "classified") -> FinalToken:
    start = position * 6
    return FinalToken(
        text="x" * 5, char_start=start, char_end=start + 5, classification=label,
        nlp_entity_type="ORG", status=status, tier=1,
    )  # fmt: skip


def test_right_span_and_label_is_a_strict_hit() -> None:
    case = extraction_case(range(4), "ORG")
    tokens = [token(0, "COMPANY"), token(1, "COMPANY"), token(2, "PERSON"), token(7, "GPE")]
    score = score_document("doc", case, tokens)
    assert (score.expected, score.found_spans, score.right_labels) == (4, 3, 2)
    assert (score.unexpected, score.missed) == (1, 1)
    assert score.span_f1 == pytest.approx(0.75)
    assert score.label_accuracy == pytest.approx(2 / 3)
    assert score.strict_f1 == pytest.approx(0.5)
    assert [(e["kind"], e["text"]) for e in score.errors] == [
        ("wrong_label", "Carol"), ("unexpected", "xxxxx"), ("missed", "Delta"),
    ]  # fmt: skip


def test_company_equals_org_and_coarse_cases_fold_places() -> None:
    coarse = with_expected(extraction_case([0, 1], "LOC"), annotated_types=["LOC", "ORG"])
    tokens = [token(0, "GPE"), token(1, "FAC"), token(5, "CARDINAL"), token(6, "COMPANY")]
    score = score_document("doc", coarse, tokens)
    assert (score.right_labels, score.unexpected) == (2, 1)


def test_unknown_and_unclassified_tokens_are_wrong_labels() -> None:
    case = extraction_case(range(3), "ORG")
    tokens = [token(0, "UNKNOWN", "needs_review"), token(1, None, "failed"), token(2, "COMPANY")]
    score = score_document("doc", case, tokens)
    assert (score.found_spans, score.right_labels, score.needs_review) == (3, 1, 1)


def test_optional_and_alternative_labels() -> None:
    case = with_expected(extraction_case([0, 1], "FAC"), alt_types=["LOC"], optional=True)
    score = score_document("doc", case, [token(0, "PERSON"), token(1, "FAC")])
    assert (score.expected, score.right_labels, score.unexpected) == (1, 1, 0)


def test_totals_add_documents_up() -> None:
    case = extraction_case(range(2), "ORG")
    first = score_document("a", case, [token(0, "COMPANY"), token(1, "COMPANY")])
    second = score_document("b", case, [token(0, "PERSON")])
    summed = total([first, second])
    assert (summed.expected, summed.found_spans, summed.right_labels) == (4, 3, 2)
    assert summed.document == "TOTAL" and summed.strict_f1 == pytest.approx(4 / 7)
    assert total([]).strict_f1 == 1.0


def test_a_candidate_the_model_rejected_is_not_a_found_entity() -> None:
    case = extraction_case(range(2), "ORG")
    tokens = [token(0, "COMPANY"), token(1, "NOT_ENTITY"), token(5, "NOT_ENTITY")]
    score = score_document("doc", case, tokens)
    assert (score.found_spans, score.unexpected, score.missed) == (1, 0, 1)
    assert score.rejected == 2
