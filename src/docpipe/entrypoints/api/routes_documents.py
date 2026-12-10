"""Submitting a document and reading its status."""

import logging
from typing import Annotated
from uuid import uuid4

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
from docpipe.domain.enums import RequestSource
from docpipe.domain.errors import RequestNotSaved
from docpipe.domain.records import RequestOrigin
from docpipe.entrypoints.api.deps import Uow
from docpipe.entrypoints.api.schemas import (
    DOCUMENT_ID_PATTERN,
    Health,
    ProcessRequest,
    ProcessResponse,
)
from docpipe.infrastructure.logging import error_fields
from docpipe.infrastructure.system import SystemClock

router = APIRouter()
log = logging.getLogger(__name__)
DocumentIdPath = Annotated[str, Path(pattern=DOCUMENT_ID_PATTERN)]


def require_json(request: Request) -> None:
    """A body sent as anything but JSON is refused before it is parsed."""
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "the body must be sent as application/json")


@router.post("/process", status_code=202, dependencies=[Depends(require_json)])
def process(body: ProcessRequest, uow: Uow, request: Request) -> ProcessResponse:
    """Accept a document. The work happens in the background; poll the status.

    The body is saved as a file first, then submitted: if the process stops between the
    two, the file is replayed on the next start.
    """
    request_id = uuid4()
    try:
        file_name = request.app.state.request_files.write(request_id, body.model_dump())
    except OSError as error:
        log.critical("request file not written", extra=error_fields(error))
        raise RequestNotSaved from error
    origin = RequestOrigin(request_id=request_id, file_name=file_name, source=RequestSource.API)
    try:
        result = SubmitDocument(uow, SystemClock()).execute(
            body.document_id, body.text, body.force, origin
        )
    except Exception:
        # The client gets this error and may send newer text; replaying this file on the
        # next start could then undo that. Only a process that stopped keeps its file.
        request.app.state.request_files.delete(file_name)
        raise
    run = result.run
    log.info(
        "request accepted",
        extra={
            "document_id": run.document_id,
            "run_id": str(run.id),
            "request_id": str(request_id),
            "action": result.action.value,
        },
    )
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
