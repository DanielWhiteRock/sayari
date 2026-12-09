"""LLM calls and their full traces."""

from uuid import UUID

from sqlalchemy import Connection, String, cast, insert, or_, select

from docpipe.domain.records import LlmCallRecord, LlmCallWithTrace, NewLlmCall
from docpipe.infrastructure.db import tables as t


class SqlLlmCallRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def record(
        self, call: NewLlmCall, request: dict[str, object], response: dict[str, object]
    ) -> UUID:
        """Store the call's numbers and, beside them, exactly what was sent and received."""
        statement = insert(t.llm_calls).values(**call.model_dump(mode="json")).returning(
            t.llm_calls.c.id
        )  # fmt: skip
        call_id: UUID = self._conn.execute(statement).scalar_one()
        self._conn.execute(
            insert(t.llm_traces).values(llm_call_id=call_id, request=request, response=response)
        )
        return call_id

    def for_token(self, token_id: UUID) -> list[LlmCallWithTrace]:
        """Every call of the token's run whose request named the token, oldest first."""
        token = t.tokens.alias("token")
        involved = or_(
            cast(t.llm_traces.c.request, String).contains(str(token_id)),
            t.llm_calls.c.id == token.c.llm_call_id,
        )
        query = (
            select(t.llm_calls, t.llm_traces.c.request, t.llm_traces.c.response)
            .join(t.llm_traces, t.llm_traces.c.llm_call_id == t.llm_calls.c.id)
            .join(t.jobs, t.jobs.c.id == t.llm_calls.c.job_id)
            .join(token, token.c.run_id == t.jobs.c.run_id)
            .where(token.c.id == token_id, involved)
            .order_by(t.llm_calls.c.created_at, t.llm_calls.c.id)
        )
        found = []
        for row in self._conn.execute(query):
            values = row._asdict()
            request, response = values.pop("request"), values.pop("response")
            call = LlmCallRecord.model_validate(values)
            found.append(LlmCallWithTrace(call=call, request=request, response=response))
        return found
