"""Submitting a document and reading its status."""

from typing import Annotated

from fastapi import APIRouter, Path
from sqlalchemy import text

from docpipe.application.status import DocumentStatus, GetStatus
from docpipe.application.submission import SubmitDocument
from docpipe.entrypoints.api.deps import Uow
from docpipe.entrypoints.api.schemas import (
    DOCUMENT_ID_PATTERN,
    Health,
    ProcessRequest,
    ProcessResponse,
)
from docpipe.infrastructure.system import SystemClock

router = APIRouter()
DocumentIdPath = Annotated[str, Path(pattern=DOCUMENT_ID_PATTERN)]


@router.post("/process", status_code=202)
def process(body: ProcessRequest, uow: Uow) -> ProcessResponse:
    """Accept a document. The work happens in the background; poll the status."""
    run = SubmitDocument(uow, SystemClock()).execute(body.document_id, body.text, body.force).run
    return ProcessResponse(
        document_id=run.document_id, run_id=run.id, run_number=run.run_number, status=run.status
    )


@router.get("/documents/{document_id}/status")
def status(document_id: DocumentIdPath, uow: Uow) -> DocumentStatus:
    return GetStatus(uow).execute(document_id)


@router.get("/health")
def health(uow: Uow) -> Health:
    with uow.begin() as tx:
        tx.connection.execute(text("select 1"))
    return Health(status="ok", database="ok")
