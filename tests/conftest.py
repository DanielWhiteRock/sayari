"""Shared fixtures. The Postgres container starts only when a test asks for it."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

# Docker Desktop on macOS cannot mount its socket into the Ryuk reaper container.
# The container is stopped by the fixture's context manager instead.
os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")

import pytest
from sqlalchemy import Connection, Engine, create_engine, text
from testcontainers.community.postgres import PostgresContainer

from docpipe.infrastructure.db.migrate import upgrade
from docpipe.infrastructure.db.tables import metadata

if TYPE_CHECKING:
    from docpipe.infrastructure.db.uow import SqlUnitOfWork


@pytest.fixture(scope="session", autouse=True)
def runtime_folders(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Logs and request copies of every test, and of the processes it starts, stay in tmp."""
    saved = {name: os.environ.get(name) for name in ("LOG_DIR", "REQUESTS_DIR")}
    os.environ["LOG_DIR"] = str(tmp_path_factory.mktemp("logs"))
    os.environ["REQUESTS_DIR"] = str(tmp_path_factory.mktemp("requests"))
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    with PostgresContainer("postgres:16-alpine", driver="psycopg") as postgres:
        yield postgres.get_connection_url()


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    upgrade(database_url)
    instance = create_engine(database_url)
    yield instance
    instance.dispose()


@pytest.fixture
def clean_db(engine: Engine) -> Engine:
    names = ", ".join(table.name for table in metadata.sorted_tables)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {names} CASCADE"))
    return engine


@pytest.fixture
def conn(clean_db: Engine) -> Iterator[Connection]:
    with clean_db.connect() as connection:
        yield connection


@pytest.fixture
def uow(clean_db: Engine) -> "SqlUnitOfWork":
    from docpipe.infrastructure.db.uow import SqlUnitOfWork

    return SqlUnitOfWork(clean_db)


@pytest.fixture(scope="session")
def seeds_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "seeds"


@pytest.fixture
def seeded(uow: "SqlUnitOfWork", seeds_dir: Path) -> "SqlUnitOfWork":
    from docpipe.infrastructure.seeds.loader import load_seeds

    load_seeds(uow, seeds_dir)
    return uow
