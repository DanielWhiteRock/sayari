"""Reading tokens: the filtered, paged query behind the tokens endpoint."""

from sqlalchemy import ColumnElement, Connection, Row, func, select

from docpipe.domain.records import TokenFilter, TokenPage, TokenRecord, TokenView
from docpipe.infrastructure.db import tables as t


def to_token(row: Row[tuple[object, ...]]) -> TokenRecord:
    return TokenRecord.model_validate(row._asdict())


def conditions(flt: TokenFilter) -> list[ColumnElement[bool]]:
    """Only tokens of a document's current run, narrowed by whichever filters are set."""
    tokens = t.tokens.c
    wanted: list[tuple[object, ColumnElement[bool]]] = [
        (flt.document_id, t.documents.c.id == flt.document_id),
        (flt.classification, tokens.classification == flt.classification),
        (flt.page, tokens.page_number == flt.page),
        (flt.status, tokens.status == flt.status),
        (flt.nlp_confidence, tokens.nlp_confidence == flt.nlp_confidence),
        (flt.nlp_entity_type, tokens.nlp_entity_type == flt.nlp_entity_type),
    ]
    return [condition for value, condition in wanted if value is not None]


def query_tokens(conn: Connection, flt: TokenFilter) -> TokenPage:
    current = t.tokens.join(t.documents, t.documents.c.current_run_id == t.tokens.c.run_id)
    where = conditions(flt)
    total = conn.execute(select(func.count()).select_from(current).where(*where)).scalar_one()
    page = (
        select(t.tokens, t.documents.c.id.label("document_id"))
        .select_from(current)
        .where(*where)
        .order_by(t.tokens.c.run_id, t.tokens.c.char_start)
        .limit(flt.limit)
        .offset(flt.offset)
    )
    items = [TokenView.model_validate(row._asdict()) for row in conn.execute(page)]
    return TokenPage(total=total, limit=flt.limit, offset=flt.offset, items=items)
