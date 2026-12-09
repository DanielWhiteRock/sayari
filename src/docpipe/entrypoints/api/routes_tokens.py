"""Querying tokens, per document and across documents, and their LLM traces."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from docpipe.application.token_reads import GetTokenTrace, ListTokens, TokenTrace
from docpipe.domain.enums import Category, NlpConfidence, TokenStatus
from docpipe.domain.records import TokenFilter
from docpipe.entrypoints.api.deps import Uow
from docpipe.entrypoints.api.routes_documents import DocumentIdPath
from docpipe.entrypoints.api.schemas import (
    CrossDocumentTokenList,
    TokenItem,
    TokenItemWithDocument,
    TokenList,
)

router = APIRouter()


def token_filter(
    classification: Category | None = None,
    page: Annotated[int | None, Query(ge=1)] = None,
    status: TokenStatus | None = None,
    nlp_confidence: NlpConfidence | None = None,
    nlp_entity_type: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TokenFilter:
    return TokenFilter(
        classification=classification,
        page=page,
        status=status,
        nlp_confidence=nlp_confidence,
        nlp_entity_type=nlp_entity_type,
        limit=limit,
        offset=offset,
    )


Filter = Annotated[TokenFilter, Depends(token_filter)]


@router.get("/documents/{document_id}/tokens")
def document_tokens(document_id: DocumentIdPath, flt: Filter, uow: Uow) -> TokenList:
    page = ListTokens(uow).execute(flt.model_copy(update={"document_id": document_id}))
    items = [TokenItem.model_validate(item) for item in page.items]
    return TokenList(total=page.total, limit=page.limit, offset=page.offset, items=items)


@router.get("/tokens")
def all_tokens(flt: Filter, uow: Uow) -> CrossDocumentTokenList:
    page = ListTokens(uow).execute(flt)
    items = [TokenItemWithDocument.model_validate(item) for item in page.items]
    return CrossDocumentTokenList(
        total=page.total, limit=page.limit, offset=page.offset, items=items
    )


@router.get("/tokens/{token_id}/trace")
def token_trace(token_id: UUID, uow: Uow) -> TokenTrace:
    return GetTokenTrace(uow).execute(token_id)
