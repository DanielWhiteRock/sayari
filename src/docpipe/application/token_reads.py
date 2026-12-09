"""Reading tokens and the LLM calls behind them."""

from datetime import datetime
from uuid import UUID

from docpipe.application.status import current_run_id
from docpipe.domain.base import Frozen
from docpipe.domain.enums import LlmOutcome
from docpipe.domain.errors import TokenNotFound
from docpipe.domain.records import TokenFilter, TokenPage
from docpipe.domain.repositories import UnitOfWork


class TraceCall(Frozen):
    """One LLM call a token was part of, with exactly what was sent and received."""

    id: UUID
    tier: int
    provider: str
    model: str
    prompt_name: str
    prompt_version: int
    input_tokens: int
    output_tokens: int
    latency_ms: int
    outcome: LlmOutcome
    error: str | None
    created_at: datetime
    request: dict[str, object]
    response: dict[str, object]


class TokenTrace(Frozen):
    token_id: UUID
    calls: list[TraceCall]


class ListTokens:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, flt: TokenFilter) -> TokenPage:
        """Tokens of current runs. Naming a document that does not exist is an error."""
        with self._uow.begin() as tx:
            if flt.document_id is not None:
                current_run_id(tx, flt.document_id)
            return tx.tokens.query(flt)


class GetTokenTrace:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, token_id: UUID) -> TokenTrace:
        with self._uow.begin() as tx:
            if tx.tokens.get(token_id) is None:
                raise TokenNotFound(f"token {token_id} does not exist")
            calls = []
            for item in tx.llm_calls.for_token(token_id):
                prompt = tx.config.prompt(item.call.prompt_id)
                fields = item.call.model_dump(exclude={"job_id", "prompt_id"})
                calls.append(
                    TraceCall(
                        **fields,
                        prompt_name=prompt.name,
                        prompt_version=prompt.version,
                        request=item.request,
                        response=item.response,
                    )
                )
        return TokenTrace(token_id=token_id, calls=calls)
