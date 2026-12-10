"""Stored records: the typed shape of each row the application reads or writes."""

from datetime import datetime
from uuid import UUID

from pydantic import Field

from docpipe.domain.base import Frozen
from docpipe.domain.enums import (
    Category,
    JobStatus,
    LlmOutcome,
    NlpConfidence,
    RequestSource,
    RunStatus,
    Stage,
    TokenStatus,
)


class DocumentRecord(Frozen):
    id: str
    current_run_id: UUID | None
    created_at: datetime


class NewRun(Frozen):
    document_id: str
    run_number: int = Field(ge=1)
    source_text: str
    text_sha256: str
    size_bytes: int = Field(ge=0)
    ruleset_version: int
    ladder_version: int
    created_at: datetime


class RunRecord(Frozen):
    """The document manifest. The source text is read separately."""

    id: UUID
    document_id: str
    run_number: int
    text_sha256: str
    size_bytes: int
    status: RunStatus
    total_tokens: int | None
    processed_count: int
    failed_count: int
    ruleset_version: int
    ladder_version: int
    created_at: datetime
    completed_at: datetime | None


class RequestOrigin(Frozen):
    """Where a submission came from: its request id, the file keeping it and the source."""

    request_id: UUID
    file_name: str = Field(min_length=1)
    source: RequestSource


class NewRequest(Frozen):
    """A request as received: the file that keeps its body and the run it was given."""

    id: UUID
    document_id: str
    run_id: UUID
    file_name: str = Field(min_length=1)
    source: RequestSource
    received_at: datetime


class RequestRecord(NewRequest):
    file_deleted_at: datetime | None


class JobRecord(Frozen):
    id: UUID
    run_id: UUID
    stage: Stage
    status: JobStatus
    attempts: int
    checkpoint: int | None
    lease_owner: str | None
    lease_expires_at: datetime | None
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    last_error: str | None


class TokenRecord(Frozen):
    id: UUID
    run_id: UUID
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
    llm_call_id: UUID | None
    classified_at: datetime | None


class NewLlmCall(Frozen):
    job_id: UUID
    tier: int
    provider: str
    model: str
    prompt_id: UUID
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)
    outcome: LlmOutcome
    error: str | None
    created_at: datetime


class LlmCallRecord(NewLlmCall):
    id: UUID


class LlmCallWithTrace(Frozen):
    call: LlmCallRecord
    request: dict[str, object]
    response: dict[str, object]


class TokenFilter(Frozen):
    document_id: str | None = None
    classification: Category | None = None
    page: int | None = Field(default=None, ge=1)
    status: TokenStatus | None = None
    nlp_confidence: NlpConfidence | None = None
    nlp_entity_type: str | None = None
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class TokenView(TokenRecord):
    """A token as a client sees it: with the document it belongs to."""

    document_id: str


class TokenPage(Frozen):
    total: int
    limit: int
    offset: int
    items: list[TokenView]
