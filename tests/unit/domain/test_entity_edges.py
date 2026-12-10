"""Edges of the value types passed between stages."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from docpipe.domain.entities import (
    ClassificationOutput,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
    LlmUsage,
    TokenClassification,
    TokenToClassify,
)
from docpipe.domain.enums import Category, NlpConfidence
from docpipe.domain.ports import StructuredAnswer

USAGE = LlmUsage(input_tokens=0, output_tokens=0, latency_ms=0)


def entity(**overrides: object) -> ExtractedEntity:
    fields: dict[str, object] = {
        "text": "Acme",
        "nlp_entity_type": "ORG",
        "char_start": 10,
        "char_end": 14,
        "page_number": 1,
        "sentence_number": 1,
        "nlp_confidence": "high",
    }
    return ExtractedEntity.model_validate(fields | overrides)


def test_an_entity_one_character_long_is_valid() -> None:
    single = entity(text="X", char_start=3, char_end=4)
    assert (single.char_start, single.char_end) == (3, 4)


@pytest.mark.parametrize(("start", "end"), [(10, 9), (10, 10), (10, 0), (0, 0)])
def test_an_entity_must_end_after_it_starts(start: int, end: int) -> None:
    with pytest.raises(ValidationError, match="char_end must be greater than char_start"):
        entity(char_start=start, char_end=end)


@pytest.mark.parametrize(
    "bad",
    [{"nlp_entity_type": ""}, {"nlp_confidence": "medium"}, {"page_number": -1}],
)
def test_an_entity_needs_a_type_a_known_band_and_a_real_page(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        entity(**bad)


def test_an_entity_parses_its_band_from_the_stored_string() -> None:
    assert entity(nlp_confidence="review").nlp_confidence is NlpConfidence.REVIEW


@pytest.mark.parametrize("field", ["first_page", "first_sentence"])
def test_a_parts_first_page_and_sentence_are_one_based(field: str) -> None:
    fields: dict[str, object] = {
        "text": "x",
        "base_offset": 0,
        "first_page": 1,
        "first_sentence": 1,
    }
    assert DocumentPart.model_validate(fields).base_offset == 0
    with pytest.raises(ValidationError):
        DocumentPart.model_validate(fields | {field: 0})


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "latency_ms"])
def test_usage_may_be_zero_but_never_negative(field: str) -> None:
    assert getattr(USAGE, field) == 0
    with pytest.raises(ValidationError):
        LlmUsage.model_validate(USAGE.model_dump() | {field: -1})


@pytest.mark.parametrize("missing", ["token_id", "classification", "confidence", "reasoning"])
def test_a_classification_missing_any_field_is_rejected(missing: str) -> None:
    fields = {
        "token_id": str(uuid4()),
        "classification": "PERSON",
        "confidence": 0.9,
        "reasoning": "a name",
    }
    del fields[missing]
    with pytest.raises(ValidationError):
        TokenClassification.model_validate(fields)


def test_a_classification_with_a_malformed_token_id_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TokenClassification.model_validate(
            {"token_id": "token-1", "classification": "PERSON", "confidence": 0.9, "reasoning": "r"}
        )


def test_model_output_with_fields_nobody_asked_for_is_rejected() -> None:
    answer = {
        "token_id": str(uuid4()),
        "classification": "PERSON",
        "confidence": 0.9,
        "reasoning": "r",
    }
    assert ClassificationOutput.model_validate({"results": [answer]}).results[0].classification is (
        Category.PERSON
    )
    with pytest.raises(ValidationError):
        ClassificationOutput.model_validate({"results": [answer | {"alternatives": ["ORG"]}]})
    with pytest.raises(ValidationError):
        ClassificationOutput.model_validate({"results": [answer], "notes": "done"})


def test_model_output_may_be_an_empty_list_of_results() -> None:
    assert ClassificationOutput.model_validate_json('{"results": []}').results == []


def test_a_response_may_answer_nothing_but_must_report_usage_and_the_raw_exchange() -> None:
    empty = ClassificationResponse(results=[], usage=USAGE, raw_request={}, raw_response={})
    assert empty.results == []
    with pytest.raises(ValidationError):
        ClassificationResponse.model_validate({"results": [], "usage": USAGE.model_dump()})


def test_a_token_to_classify_may_have_empty_context_for_the_rules_scope() -> None:
    token = TokenToClassify(token_id=uuid4(), text="Acme", nlp_entity_type="ORG", context="")
    assert token.context == ""


def test_a_structured_answer_cannot_be_changed_once_returned() -> None:
    answer = StructuredAnswer(data={"passed": True}, usage=USAGE)
    with pytest.raises(ValidationError):
        answer.usage = LlmUsage(input_tokens=9, output_tokens=9, latency_ms=9)  # type: ignore[misc]
    assert answer.usage == USAGE
