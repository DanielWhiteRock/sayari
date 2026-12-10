"""Add the requests table: one row per request, naming the file that keeps its body.

Revision 0001 creates the schema from the current model, so on a new database the table
may already exist; it is created here only when it is missing. The columns are written
out: a migration must not change when the model changes later.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("requests"):
        return
    op.create_table(
        "requests",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            sa.Text,
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("file_name", sa.Text, nullable=False),
        sa.Column("source", sa.Text, nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("file_deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("source IN ('api', 'replay')", name="ck_requests_source"),
    )
    op.create_index("ix_requests_run", "requests", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_requests_run", table_name="requests")
    op.drop_table("requests")
