"""Initial schema: the ten tables.

The first revision creates the tables from the table definitions. Every later
change must be an explicit migration and must not edit this file.
"""

from alembic import op

from docpipe.infrastructure.db.tables import metadata

revision = "0001"
down_revision = None


def upgrade() -> None:
    metadata.create_all(op.get_bind())


def downgrade() -> None:
    metadata.drop_all(op.get_bind())
