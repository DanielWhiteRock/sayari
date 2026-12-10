"""Request and response bodies of the HTTP API."""

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from docpipe.domain.enums import Category, NlpConfidence, RunStatus, TokenStatus

DOCUMENT_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"
DocumentId = Annotated[str, Field(pattern=DOCUMENT_ID_PATTERN)]


class ProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    document_id: DocumentId
    text: str
    force: bool = False

    @field_validator("text")
    @classmethod
    def storable_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or only whitespace")
        if "\x00" in value:
            raise ValueError("text must not contain NUL characters")
        if any("\ud800" <= char <= "\udfff" for char in value):
            raise ValueError("text must not contain unpaired surrogate characters")
        return value


class ProcessResponse(BaseModel):
    document_id: str
    run_id: UUID
    run_number: int
    status: RunStatus


class TokenItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    text: str
    nlp_entity_type: str
    char_start: int
    char_end: int
    page_number: int
    sentence_number: int
    nlp_confidence: NlpConfidence
    status: TokenStatus
    tier: int
    classification: Category | None
    confidence: float | None
    reasoning: str | None
    classified_at: datetime | None


class TokenItemWithDocument(TokenItem):
    document_id: str


class TokenList(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[TokenItem]


class CrossDocumentTokenList(TokenList):
    items: list[TokenItemWithDocument]  # type: ignore[assignment]


class Health(BaseModel):
    status: str
    database: str
