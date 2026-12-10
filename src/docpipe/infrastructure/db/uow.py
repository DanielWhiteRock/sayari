"""Unit of work: one database transaction with the repositories bound to it."""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Connection, Engine

from docpipe.infrastructure.db.config_repo import SqlConfigRepository
from docpipe.infrastructure.db.document_repo import SqlDocumentRepository
from docpipe.infrastructure.db.job_repo import SqlJobRepository
from docpipe.infrastructure.db.llm_call_repo import SqlLlmCallRepository
from docpipe.infrastructure.db.request_repo import SqlRequestRepository
from docpipe.infrastructure.db.run_repo import SqlRunRepository
from docpipe.infrastructure.db.token_repo import SqlTokenRepository


class SqlTransaction:
    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.config = SqlConfigRepository(connection)
        self.documents = SqlDocumentRepository(connection)
        self.runs = SqlRunRepository(connection)
        self.jobs = SqlJobRepository(connection)
        self.requests = SqlRequestRepository(connection)
        self.tokens = SqlTokenRepository(connection)
        self.llm_calls = SqlLlmCallRepository(connection)


class SqlUnitOfWork:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @contextmanager
    def begin(self) -> Iterator[SqlTransaction]:
        """Commit on normal exit, roll back if the block raises."""
        with self._engine.begin() as connection:
            yield SqlTransaction(connection)
