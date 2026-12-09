"""Value types passed between the pipeline stages and their ports."""

from typing import Self
from uuid import UUID

from pydantic import Field, model_validator

from docpipe.domain.base import Frozen
from docpipe.domain.enums import Category, NlpConfidence


class DocumentPart(Frozen):
    """A slice of a document small enough to extract in one go."""

    text: str
    base_offset: int = Field(ge=0)
    first_page: int = Field(ge=1)
    first_sentence: int = Field(ge=1)


class ExtractedEntity(Frozen):
    """An entity found by NLP. Offsets are character positions in the whole document."""

    text: str = Field(min_length=1)
    nlp_entity_type: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int
    page_number: int = Field(ge=1)
    sentence_number: int = Field(ge=1)
    nlp_confidence: NlpConfidence

    @model_validator(mode="after")
    def end_is_after_start(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class TokenToClassify(Frozen):
    token_id: UUID
    text: str
    nlp_entity_type: str
    context: str


class ClassificationRequest(Frozen):
    model: str
    prompt_template: str
    tokens: list[TokenToClassify] = Field(min_length=1)


class TokenClassification(Frozen):
    token_id: UUID
    classification: Category
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class ClassificationOutput(Frozen):
    """Exactly what the LLM is asked to return for a batch."""

    results: list[TokenClassification]


class LlmUsage(Frozen):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)


class ClassificationResponse(Frozen):
    results: list[TokenClassification]
    usage: LlmUsage
    raw_request: dict[str, object]
    raw_response: dict[str, object]
