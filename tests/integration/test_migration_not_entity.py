"""Migration 0002 lets a token be stored as NOT_ENTITY, also on a database created before it."""

from sqlalchemy import Engine, text

from docpipe.infrastructure.db.migrate import upgrade

OLD = (
    "'PERSON', 'COMPANY', 'ADDRESS', 'DATE', 'NORP', 'FAC', 'GPE', 'LOC', 'PRODUCT', 'EVENT', "
    "'WORK_OF_ART', 'LAW', 'LANGUAGE', 'TIME', 'PERCENT', 'MONEY', 'QUANTITY', 'ORDINAL', "
    "'CARDINAL', 'UNKNOWN'"
)
DEFINITION = text(
    "select pg_get_constraintdef(oid) from pg_constraint where conname = 'ck_tokens_classification'"
)


def test_an_older_database_gains_the_not_entity_category(engine: Engine, database_url: str) -> None:
    with engine.begin() as connection:
        connection.execute(text("alter table tokens drop constraint ck_tokens_classification"))
        connection.execute(
            text(
                "alter table tokens add constraint ck_tokens_classification "
                f"check (classification in ({OLD}))"
            )
        )
        connection.execute(text("update alembic_version set version_num = '0001'"))
        assert "NOT_ENTITY" not in connection.execute(DEFINITION).scalar_one()
    upgrade(database_url)
    with engine.begin() as connection:
        assert "NOT_ENTITY" in connection.execute(DEFINITION).scalar_one()
        assert connection.execute(text("select version_num from alembic_version")).scalar_one() == (
            "0002"
        )
    upgrade(database_url)  # running it again changes nothing
