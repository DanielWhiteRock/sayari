"""Migrations on a database of their own: from nothing to head, back down, and up again."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.exc import IntegrityError

from docpipe.infrastructure.db.migrate import alembic_config, upgrade
from docpipe.infrastructure.db.tables import metadata
from tests.support.db import add_document, add_run, add_token

MODEL_TABLES = {table.name for table in metadata.sorted_tables}
NOT_ENTITY = text("update tokens set classification = 'NOT_ENTITY' where char_start = 0")


def as_admin(engine: Engine, statement: str) -> None:
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.execute(text(statement))


def url_for(database_url: str, database: str, login: tuple[str, str] | None = None) -> str:
    url = make_url(database_url).set(database=database)
    if login is not None:
        url = url.set(username=login[0], password=login[1])
    return url.render_as_string(hide_password=False)


@pytest.fixture
def scratch_url(database_url: str, engine: Engine) -> Iterator[str]:
    """An empty database in the same server, dropped afterwards."""
    name = f"scratch_{uuid4().hex[:12]}"
    as_admin(engine, f"create database {name}")
    yield url_for(database_url, name)
    as_admin(engine, f"drop database {name} with (force)")


@pytest.fixture
def scratch(scratch_url: str) -> Iterator[Engine]:
    instance = create_engine(scratch_url)
    yield instance
    instance.dispose()


def tables_in(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        rows = connection.execute(
            text("select tablename from pg_tables where schemaname = 'public'")
        )
        return set(rows.scalars())


def revision_of(engine: Engine) -> str | None:
    with engine.connect() as connection:
        found = connection.execute(text("select version_num from alembic_version")).scalar()
    return None if found is None else str(found)


def test_an_empty_database_migrates_to_head_with_every_table(
    scratch_url: str, scratch: Engine
) -> None:
    assert tables_in(scratch) == set()
    upgrade(scratch_url)
    assert tables_in(scratch) == MODEL_TABLES | {"alembic_version"}
    assert revision_of(scratch) == "0003"


def test_the_migrated_schema_has_no_drift_from_the_table_definitions(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url)
    with scratch.connect() as connection:
        differences = compare_metadata(MigrationContext.configure(connection), metadata)
    assert differences == []


def test_migrating_twice_changes_nothing_and_keeps_the_data(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url)
    with scratch.begin() as connection:
        add_document(connection)
        add_token(connection, add_run(connection), classification="NOT_ENTITY")
    upgrade(scratch_url)
    with scratch.connect() as connection:
        stored = connection.execute(text("select classification from tokens")).scalar_one()
    assert (stored, revision_of(scratch)) == ("NOT_ENTITY", "0003")


def test_migrations_can_be_applied_one_revision_at_a_time(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url, "0001")
    assert revision_of(scratch) == "0001"
    assert tables_in(scratch) == MODEL_TABLES | {"alembic_version"}
    upgrade(scratch_url)
    assert revision_of(scratch) == "0003"


def test_stepping_back_one_revision_relabels_not_entity_tokens_and_forbids_new_ones(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url)
    with scratch.begin() as connection:
        add_document(connection)
        run_id = add_run(connection)
        add_token(connection, run_id, 0, 5, classification="NOT_ENTITY", status="classified")
        add_token(connection, run_id, 10, 15, classification="PERSON", status="classified")
        add_token(connection, run_id, 20, 25)

    command.downgrade(alembic_config(scratch_url), "0001")

    assert revision_of(scratch) == "0001"
    with scratch.connect() as connection:
        rows = connection.execute(
            text("select char_start, classification, status from tokens order by char_start")
        ).all()
        assert [tuple(row) for row in rows] == [
            (0, "UNKNOWN", "classified"),
            (10, "PERSON", "classified"),
            (20, None, "pending"),
        ]
        with pytest.raises(IntegrityError, match="ck_tokens_classification"):
            connection.execute(NOT_ENTITY)


def test_upgrading_again_after_stepping_back_allows_not_entity_once_more(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url)
    with scratch.begin() as connection:
        add_document(connection)
        add_token(connection, add_run(connection), 0, 5, classification="PERSON")
    command.downgrade(alembic_config(scratch_url), "0001")
    upgrade(scratch_url)
    with scratch.begin() as connection:
        connection.execute(NOT_ENTITY)
        stored = connection.execute(text("select classification from tokens")).scalar_one()
    assert stored == "NOT_ENTITY"


def test_stepping_back_to_nothing_removes_every_table_and_can_be_rebuilt(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url)
    command.downgrade(alembic_config(scratch_url), "base")
    assert tables_in(scratch) == {"alembic_version"}
    assert revision_of(scratch) is None
    upgrade(scratch_url)
    assert tables_in(scratch) == MODEL_TABLES | {"alembic_version"}


@pytest.fixture
def awkward_login(engine: Engine) -> Iterator[tuple[str, str]]:
    """A role whose password needs escaping in a URL and in an ini file."""
    role, password = f"migrator_{uuid4().hex[:8]}", "50%off&more"
    as_admin(engine, f"create role {role} login superuser password '{password}'")
    yield role, password
    as_admin(engine, f"drop role {role}")


def test_a_database_password_containing_a_percent_sign_does_not_break_migration(
    awkward_login: tuple[str, str], database_url: str, scratch_url: str, scratch: Engine
) -> None:
    role, _ = awkward_login
    name = make_url(scratch_url).database
    assert name is not None
    upgrade(url_for(database_url, name, login=awkward_login))
    assert revision_of(scratch) == "0003"
    with scratch.connect() as connection:
        owner = connection.execute(
            text("select tableowner from pg_tables where tablename = 'tokens'")
        ).scalar_one()
    assert owner == role


def test_a_database_from_before_the_requests_table_gets_it_on_upgrade(
    scratch_url: str, scratch: Engine
) -> None:
    upgrade(scratch_url, "0002")
    as_admin(scratch, "drop table requests")  # what a 0002 database built earlier looks like
    assert "requests" not in tables_in(scratch)
    upgrade(scratch_url)
    assert "requests" in tables_in(scratch) and revision_of(scratch) == "0003"
    with scratch.connect() as connection:
        context = MigrationContext.configure(connection)
        assert compare_metadata(context, metadata) == []
