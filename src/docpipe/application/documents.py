"""Listing documents and reading the text of a document's current run."""

from datetime import datetime

from docpipe.application.status import current_run_id
from docpipe.domain.base import Frozen
from docpipe.domain.enums import RunStatus
from docpipe.domain.repositories import UnitOfWork


class DocumentSummary(Frozen):
    document_id: str
    run_number: int
    status: RunStatus
    size_bytes: int
    processed_count: int
    total_tokens: int | None
    failed_count: int
    created_at: datetime
    completed_at: datetime | None


class DocumentList(Frozen):
    total: int
    limit: int
    offset: int
    items: list[DocumentSummary]


class DocumentText(Frozen):
    document_id: str
    run_number: int
    text: str


class ListDocuments:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, limit: int, offset: int) -> DocumentList:
        with self._uow.begin() as tx:
            runs, total = tx.runs.current(limit, offset)
        fields = set(DocumentSummary.model_fields)
        items = [DocumentSummary(**run.model_dump(include=fields)) for run in runs]
        return DocumentList(total=total, limit=limit, offset=offset, items=items)


class GetDocumentText:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, document_id: str) -> DocumentText:
        with self._uow.begin() as tx:
            run = tx.runs.get(current_run_id(tx, document_id))
            text = tx.runs.source_text(run.id)
        return DocumentText(document_id=document_id, run_number=run.run_number, text=text)
