"""Golden cases: what a case may expect, and the checks that keep a wrong case out."""

from collections.abc import Mapping

import pytest

from docpipe.domain.config_models import GoldenCase
from docpipe.domain.enums import Category, Stage
from docpipe.domain.errors import InvalidConfig
from docpipe.domain.golden import (
    ExpectedEntity,
    ExtractionExpectation,
    classification_expectation,
    extraction_expectation,
    to_coarse,
    validate_golden_case,
)

TEXT = "Zoë Müller joined Acme Corp in Paris."


def found(needle: str, label: str, **extra: object) -> dict[str, object]:
    start = TEXT.index(needle)
    return {"text": needle, "type": label, "char_start": start, "char_end": start + len(needle)} | (
        extra
    )


def extraction_case(expected: Mapping[str, object]) -> GoldenCase:
    return GoldenCase(
        dataset="default", target_stage=Stage.EXTRACTION, text=TEXT, expected=dict(expected)
    )


def classification_case(**expected: object) -> GoldenCase:
    fields: dict[str, object] = {
        "token": "Acme Corp",
        "nlp_entity_type": "ORG",
        "classification": "COMPANY",
    }
    return GoldenCase(
        dataset="default",
        target_stage=Stage.CLASSIFICATION,
        text=TEXT,
        expected=fields | expected,
    )


def expected_entity(label: str, alt_types: list[str] | None = None) -> ExpectedEntity:
    return ExpectedEntity(text="x", type=label, char_start=0, char_end=1, alt_types=alt_types or [])


@pytest.mark.parametrize(
    ("label", "coarse"),
    [("COMPANY", "ORG"), ("GPE", "LOC"), ("FAC", "LOC"), ("PERSON", "PERSON"), ("ORG", "ORG")],
)
def test_coarse_scheme_folds_companies_into_org_and_places_into_loc(
    label: str, coarse: str
) -> None:
    assert to_coarse(label) == coarse


@pytest.mark.parametrize(
    ("expected", "alt_types", "label", "coarse", "accepted"),
    [
        ("PERSON", [], "PERSON", False, True),
        ("PERSON", [], "ORG", False, False),
        ("ORG", [], "COMPANY", False, False),
        ("ORG", [], "COMPANY", True, True),
        ("GPE", [], "LOC", False, False),
        ("GPE", [], "FAC", True, True),
        ("GPE", ["NORP"], "NORP", False, True),
        ("PERSON", ["COMPANY"], "ORG", True, True),
        ("PERSON", ["COMPANY"], "ORG", False, False),
        ("PERSON", [], "person", False, False),
        ("PERSON", [], "DATE", True, False),
    ],
)
def test_an_expected_entity_accepts_its_type_its_alternatives_and_coarse_equivalents(
    expected: str, alt_types: list[str], label: str, coarse: bool, accepted: bool
) -> None:
    assert expected_entity(expected, alt_types).accepts(label, coarse) is accepted


def test_a_case_without_annotated_types_is_fine_grained_and_scopes_every_label() -> None:
    expectation = ExtractionExpectation(entities=[])
    assert expectation.coarse is False
    assert expectation.in_scope("PERSON") and expectation.in_scope("ANYTHING")


@pytest.mark.parametrize(
    ("label", "in_scope"),
    [("ORG", True), ("COMPANY", True), ("GPE", True), ("LOC", True), ("PERSON", False)],
)
def test_annotated_types_scope_labels_by_their_coarse_form(label: str, in_scope: bool) -> None:
    expectation = ExtractionExpectation(entities=[], annotated_types=["ORG", "LOC"])
    assert expectation.coarse is True
    assert expectation.in_scope(label) is in_scope


def test_an_empty_list_of_annotated_types_is_coarse_with_nothing_in_scope() -> None:
    expectation = ExtractionExpectation(entities=[], annotated_types=[])
    assert expectation.coarse is True and not expectation.in_scope("PERSON")


def test_an_extraction_case_parses_its_entities_with_their_defaults() -> None:
    case = extraction_case(
        {"entities": [found("Zoë Müller", "PERSON"), found("Paris", "GPE", optional=True)]}
    )
    expectation = extraction_expectation(case)
    assert [(item.text, item.type, item.optional) for item in expectation.entities] == [
        ("Zoë Müller", "PERSON", False),
        ("Paris", "GPE", True),
    ]
    assert expectation.entities[0].alt_types == [] and expectation.annotated_types is None


def test_a_case_expecting_no_entities_is_valid() -> None:
    assert extraction_expectation(extraction_case({"entities": []})).entities == []


def test_offsets_count_characters_so_accents_before_an_entity_do_not_shift_it() -> None:
    case = extraction_case({"entities": [found("Acme Corp", "ORG")]})
    (entity,) = extraction_expectation(case).entities
    assert (entity.char_start, entity.char_end) == (18, 27)


@pytest.mark.parametrize(
    ("start", "end"),
    [(19, 28), (18, 26), (17, 27), (27, 18), (100, 109)],
)
def test_offsets_that_do_not_point_at_the_entity_text_are_refused(start: int, end: int) -> None:
    entity = {"text": "Acme Corp", "type": "ORG", "char_start": start, "char_end": end}
    with pytest.raises(InvalidConfig, match=f"offsets {start}-{end} do not match"):
        extraction_expectation(extraction_case({"entities": [entity]}))


def test_one_wrong_entity_among_right_ones_refuses_the_case() -> None:
    wrong = found("Paris", "GPE") | {"char_start": 0, "char_end": 5}
    case = extraction_case({"entities": [found("Acme Corp", "ORG"), wrong]})
    with pytest.raises(InvalidConfig, match="offsets 0-5"):
        validate_golden_case(case)


@pytest.mark.parametrize(
    ("expected", "fields"),
    [
        ({}, "entities"),
        ({"entities": "Acme"}, "entities"),
        (
            {"entities": [{"text": "Acme Corp", "type": "ORG"}]},
            "entities.0.char_end, entities.0.char_start",
        ),
        ({"entities": [found("Acme Corp", "")]}, "entities.0.type"),
        ({"entities": [found("Acme Corp", "ORG", char_start=-1)]}, "entities.0.char_start"),
        ({"entities": [], "notes": "typo"}, "notes"),
        ({"entities": [found("Acme Corp", "ORG", colour="red")]}, "entities.0.colour"),
    ],
)
def test_a_malformed_extraction_expectation_names_the_stage_and_the_bad_fields(
    expected: dict[str, object], fields: str
) -> None:
    with pytest.raises(InvalidConfig) as caught:
        extraction_expectation(extraction_case(expected))
    assert str(caught.value) == f"golden case for extraction: invalid 'expected' ({fields})"


def test_a_classification_case_parses_its_token_type_and_label() -> None:
    expectation = classification_expectation(classification_case())
    assert (expectation.token, expectation.nlp_entity_type, expectation.classification) == (
        "Acme Corp",
        "ORG",
        Category.COMPANY,
    )


@pytest.mark.parametrize("token", ["Globex", "acme corp", "Acme  Corp"])
def test_a_classification_token_must_occur_in_the_text_exactly(token: str) -> None:
    with pytest.raises(InvalidConfig, match="token does not occur in the text"):
        classification_expectation(classification_case(token=token))


@pytest.mark.parametrize(
    ("override", "fields"),
    [
        ({"classification": "ORG"}, "classification"),
        ({"classification": "company"}, "classification"),
        ({"token": ""}, "token"),
        ({"nlp_entity_type": ""}, "nlp_entity_type"),
        ({"token": "", "classification": "NOPE"}, "classification, token"),
        ({"confidence": 0.9}, "confidence"),
    ],
)
def test_a_malformed_classification_expectation_names_the_stage_and_the_bad_fields(
    override: dict[str, object], fields: str
) -> None:
    with pytest.raises(InvalidConfig) as caught:
        classification_expectation(classification_case(**override))
    assert str(caught.value) == f"golden case for classification: invalid 'expected' ({fields})"


def test_a_missing_classification_field_is_reported_by_name() -> None:
    case = GoldenCase(
        dataset="default",
        target_stage=Stage.CLASSIFICATION,
        text=TEXT,
        expected={"token": "Acme Corp"},
    )
    with pytest.raises(InvalidConfig, match=r"\(classification, nlp_entity_type\)"):
        validate_golden_case(case)


def test_a_case_is_checked_against_the_rules_of_its_own_stage() -> None:
    extraction_shaped = {"entities": [found("Acme Corp", "ORG")]}
    as_classification = GoldenCase(
        dataset="default", target_stage=Stage.CLASSIFICATION, text=TEXT, expected=extraction_shaped
    )
    with pytest.raises(InvalidConfig, match="golden case for classification"):
        validate_golden_case(as_classification)
    validate_golden_case(extraction_case(extraction_shaped))
    validate_golden_case(classification_case())
