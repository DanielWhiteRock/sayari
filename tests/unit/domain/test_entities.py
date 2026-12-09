"""Value types validate at the boundary and cannot be mutated."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from docpipe.domain.entities import (
    ClassificationOutput,
    ClassificationRequest,
    DocumentPart,
    ExtractedEntity,
    LlmUsage,
    TokenClassification,
    TokenToClassify,
)
from docpipe.domain.enums import Category, NlpConfidence


def entity(**overrides: object) -> ExtractedEntity:
    fields: dict[str, object] = {
        "text": "John Smith",
        "nlp_entity_type": "PERSON",
        "char_start": 0,
        "char_end": 10,
        "page_number": 1,
        "sentence_number": 1,
        "nlp_confidence": NlpConfidence.LOW,
    }
    return ExtractedEntity.model_validate(fields | overrides)


def classification(**overrides: object) -> TokenClassification:
    fields: dict[str, object] = {
        "token_id": uuid4(),
        "classification": Category.PERSON,
        "confidence": 0.9,
        "reasoning": "A personal name.",
    }
    return TokenClassification.model_validate(fields | overrides)


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2, -1])
def test_confidence_must_be_in_unit_interval(bad: float) -> None:
    with pytest.raises(ValidationError):
        classification(confidence=bad)


@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_confidence_accepts_the_bounds(edge: float) -> None:
    assert classification(confidence=edge).confidence == edge


def test_classification_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError):
        classification(classification="ORG")


def test_classification_parses_category_from_string() -> None:
    assert classification(classification="COMPANY").classification is Category.COMPANY


def test_entity_requires_end_after_start() -> None:
    with pytest.raises(ValidationError):
        entity(char_start=5, char_end=5)


def test_entity_rejects_negative_start() -> None:
    with pytest.raises(ValidationError):
        entity(char_start=-1)


def test_entity_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        entity(text="")


@pytest.mark.parametrize("field", ["page_number", "sentence_number"])
def test_entity_positions_are_one_based(field: str) -> None:
    with pytest.raises(ValidationError):
        entity(**{field: 0})


def test_models_are_frozen() -> None:
    item = entity()
    with pytest.raises(ValidationError):
        item.text = "changed"  # type: ignore[misc]


def test_models_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        entity(colour="blue")


def test_document_part_rejects_negative_offset() -> None:
    with pytest.raises(ValidationError):
        DocumentPart(text="x", base_offset=-1, first_page=1, first_sentence=1)


def test_usage_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        LlmUsage(input_tokens=-1, output_tokens=0, latency_ms=0)


def test_request_needs_at_least_one_token() -> None:
    with pytest.raises(ValidationError):
        ClassificationRequest(model="m", prompt_template="p", tokens=[])


def test_request_holds_tokens_in_order() -> None:
    first = TokenToClassify(token_id=uuid4(), text="a", nlp_entity_type="PERSON", context="a b")
    second = TokenToClassify(token_id=uuid4(), text="b", nlp_entity_type="ORG", context="a b")
    request = ClassificationRequest(model="m", prompt_template="p", tokens=[first, second])
    assert [token.text for token in request.tokens] == ["a", "b"]


def test_output_round_trips_through_json() -> None:
    output = ClassificationOutput(results=[classification()])
    assert ClassificationOutput.model_validate_json(output.model_dump_json()) == output
