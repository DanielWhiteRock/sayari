"""What a golden case expects, typed per stage."""

from pydantic import Field, ValidationError

from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.enums import Category, Stage
from docpipe.domain.errors import InvalidConfig


class ExpectedEntity(Frozen):
    text: str = Field(min_length=1)
    type: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)


class ExtractionExpectation(Frozen):
    entities: list[ExpectedEntity]


class ClassificationExpectation(Frozen):
    token: str = Field(min_length=1)
    nlp_entity_type: str = Field(min_length=1)
    classification: Category


def extraction_expectation(case: GoldenCase) -> ExtractionExpectation:
    """The entities an extraction case expects. Offsets must point at the entity's text."""
    expected = _parse(ExtractionExpectation, case)
    for entity in expected.entities:
        if case.text[entity.char_start : entity.char_end] != entity.text:
            raise InvalidConfig(
                f"golden case: offsets {entity.char_start}-{entity.char_end} "
                "do not match the entity text"
            )
    return expected


def classification_expectation(case: GoldenCase) -> ClassificationExpectation:
    """The label a classification case expects. The token must occur in the text."""
    expected = _parse(ClassificationExpectation, case)
    if expected.token not in case.text:
        raise InvalidConfig("golden case: the token does not occur in the text")
    return expected


def validate_golden_case(case: GoldenCase) -> None:
    if case.target_stage is Stage.EXTRACTION:
        extraction_expectation(case)
    else:
        classification_expectation(case)


def _parse[T: Frozen](model: type[T], case: GoldenCase) -> T:
    try:
        return model.model_validate(case.expected)
    except ValidationError as error:
        fields = sorted({".".join(str(part) for part in item["loc"]) for item in error.errors()})
        raise InvalidConfig(
            f"golden case for {case.target_stage.value}: invalid 'expected' ({', '.join(fields)})"
        ) from None
