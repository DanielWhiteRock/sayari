"""Unit of work: one database transaction with the repositories bound to it."""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Connection, Engine

from docpipe.infrastructure.db.config_repo import SqlConfigRepository


class SqlTransaction:
    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.config = SqlConfigRepository(connection)


class SqlUnitOfWork:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @contextmanager
    def begin(self) -> Iterator[SqlTransaction]:
        """Commit on normal exit, roll back if the block raises."""
        with self._engine.begin() as connection:
            yield SqlTransaction(connection)
