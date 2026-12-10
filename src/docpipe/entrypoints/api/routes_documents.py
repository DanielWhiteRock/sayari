"""Submitting a document and reading its status."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from sqlalchemy import text

from docpipe.application.documents import (
    DocumentList,
    DocumentText,
    GetDocumentText,
    ListDocuments,
)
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


def require_json(request: Request) -> None:
    """A body sent as anything but JSON is refused before it is parsed."""
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "the body must be sent as application/json")


@router.post("/process", status_code=202, dependencies=[Depends(require_json)])
def process(body: ProcessRequest, uow: Uow) -> ProcessResponse:
    """Accept a document. The work happens in the background; poll the status."""
    run = SubmitDocument(uow, SystemClock()).execute(body.document_id, body.text, body.force).run
    return ProcessResponse(
        document_id=run.document_id, run_id=run.id, run_number=run.run_number, status=run.status
    )


@router.get("/documents/{document_id}/status")
def status(document_id: DocumentIdPath, uow: Uow) -> DocumentStatus:
    return GetStatus(uow).execute(document_id)


@router.get("/documents")
def documents(
    uow: Uow,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentList:
    """Every document with the progress of its current run. The text is not included."""
    return ListDocuments(uow).execute(limit, offset)


@router.get("/documents/{document_id}/text")
def document_text(document_id: DocumentIdPath, uow: Uow) -> DocumentText:
    """The text of the current run, which token offsets refer to."""
    return GetDocumentText(uow).execute(document_id)


@router.get("/health")
def health(uow: Uow) -> Health:
    with uow.begin() as tx:
        tx.connection.execute(text("select 1"))
    return Health(status="ok", database="ok")
