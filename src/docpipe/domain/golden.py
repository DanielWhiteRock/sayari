"""What a golden case expects, typed per stage."""

from pydantic import Field, ValidationError

from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.enums import Category, Stage
from docpipe.domain.errors import InvalidConfig

COARSE = {"COMPANY": "ORG", "GPE": "LOC", "FAC": "LOC"}


def to_coarse(label: str) -> str:
    """The label in the five-type scheme many datasets use (PERSON, ORG, LOC, DATE, MONEY)."""
    return COARSE.get(label, label)


class ExpectedEntity(Frozen):
    text: str = Field(min_length=1)
    type: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)
    alt_types: list[str] = Field(default_factory=list)  # other labels that are also right
    optional: bool = False  # debatable: finding it or not is never counted

    def accepts(self, label: str, coarse: bool) -> bool:
        allowed = {self.type, *self.alt_types}
        if coarse:
            return to_coarse(label) in {to_coarse(item) for item in allowed}
        return label in allowed


class ExtractionExpectation(Frozen):
    entities: list[ExpectedEntity]
    # When set, the case was annotated with these coarse types only: finds of any
    # other type are outside its scope, and labels are compared in the coarse scheme.
    annotated_types: list[str] | None = None

    @property
    def coarse(self) -> bool:
        return self.annotated_types is not None

    def in_scope(self, label: str) -> bool:
        return self.annotated_types is None or to_coarse(label) in self.annotated_types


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
