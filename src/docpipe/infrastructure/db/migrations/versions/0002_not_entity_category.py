"""Allow the NOT_ENTITY classification.

The classifier may now decide that an extracted candidate is not an entity at all.
A database created by revision 0001 before this change has the older list in its
check constraint, so the constraint is replaced. The list is written out here: a
migration must not change when the enum changes later.
"""

from alembic import op

revision = "0002"
down_revision = "0001"

BEFORE = (
    "PERSON", "COMPANY", "ADDRESS", "DATE", "NORP", "FAC", "GPE", "LOC", "PRODUCT", "EVENT",
    "WORK_OF_ART", "LAW", "LANGUAGE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL",
    "CARDINAL", "UNKNOWN",
)  # fmt: skip
NAME = "ck_tokens_classification"


def replace_constraint(allowed: tuple[str, ...]) -> None:
    values = ", ".join(f"'{value}'" for value in allowed)
    op.execute(f"ALTER TABLE tokens DROP CONSTRAINT IF EXISTS {NAME}")
    op.execute(f"ALTER TABLE tokens ADD CONSTRAINT {NAME} CHECK (classification IN ({values}))")


def upgrade() -> None:
    replace_constraint((*BEFORE, "NOT_ENTITY"))


def downgrade() -> None:
    op.execute("UPDATE tokens SET classification = 'UNKNOWN' WHERE classification = 'NOT_ENTITY'")
    replace_constraint(BEFORE)
