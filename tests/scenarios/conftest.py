"""One live stack for all scenario tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, text

from docpipe.infrastructure.db.tables import metadata
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.seeds.loader import load_seeds
from tests.support.stack import Stack


@pytest.fixture(scope="module")
def live_stack(
    database_url: str, engine: Engine, seeds_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Stack]:
    names = ", ".join(table.name for table in metadata.sorted_tables)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {names} CASCADE"))
    load_seeds(SqlUnitOfWork(engine), seeds_dir)
    stack = Stack(database_url, engine, tmp_path_factory.mktemp("stack-logs"))
    stack.start()
    try:
        yield stack
    finally:
        stack.stop()
