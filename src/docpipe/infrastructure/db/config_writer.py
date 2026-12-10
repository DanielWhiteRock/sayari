"""Low-level writes of configuration versions, shared by drafts and seeding."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import Connection, func, insert, select, text

from docpipe.domain.config_models import NewTier, PromptVersion, RulerPattern
from docpipe.domain.enums import ConfigStatus, PromptKind
from docpipe.infrastructure.db import tables as t


def lock_kind(conn: Connection, kind: str) -> None:
    """Let one transaction at a time number or activate versions of a kind of configuration.

    Without it two transactions both read the same "latest" state: two drafts get one
    version number, or two versions end up active. The lock is released at commit or
    rollback; the statements after it see what the previous holder committed.
    """
    conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"config:{kind}"})


def max_prompt_version(conn: Connection, name: str) -> int:
    query = select(func.max(t.prompts.c.version)).where(t.prompts.c.name == name)
    return conn.execute(query).scalar_one() or 0


def max_ruleset_version(conn: Connection) -> int:
    query = select(func.max(t.entity_ruler_patterns.c.ruleset_version))
    return conn.execute(query).scalar_one() or 0


def max_ladder_version(conn: Connection) -> int:
    return conn.execute(select(func.max(t.escalation_tiers.c.ladder_version))).scalar_one() or 0


def insert_prompt(
    conn: Connection,
    name: str,
    kind: PromptKind,
    version: int,
    template: str,
    status: ConfigStatus,
    created_by: str,
) -> PromptVersion:
    statement = (
        insert(t.prompts)
        .values(
            name=name,
            kind=kind.value,
            version=version,
            template=template,
            status=status.value,
            created_by=created_by,
        )
        .returning(t.prompts.c.id)
    )
    prompt_id: UUID = conn.execute(statement).scalar_one()
    return PromptVersion(
        id=prompt_id, name=name, kind=kind, version=version, template=template, status=status
    )


def insert_ruleset(
    conn: Connection,
    version: int,
    patterns: Sequence[RulerPattern],
    status: ConfigStatus,
    created_by: str,
) -> None:
    rows = [
        {
            "ruleset_version": version,
            "label": item.label,
            "pattern": item.pattern,
            "confidence": item.confidence.value,
            "status": status.value,
            "created_by": created_by,
        }
        for item in patterns
    ]
    if rows:
        conn.execute(insert(t.entity_ruler_patterns), rows)


def insert_ladder(
    conn: Connection, version: int, tiers: Sequence[NewTier], status: ConfigStatus
) -> None:
    rows = [
        {
            "ladder_version": version,
            "level": tier.level,
            "model": tier.model,
            "prompt_id": tier.prompt_id,
            "context_scope": tier.context_scope.value,
            "accept_threshold": tier.accept_threshold,
            "batch_size": tier.batch_size,
            "status": status.value,
        }
        for tier in tiers
    ]
    conn.execute(insert(t.escalation_tiers), rows)


def prompt_id(conn: Connection, name: str, version: int) -> UUID:
    query = select(t.prompts.c.id).where(t.prompts.c.name == name, t.prompts.c.version == version)
    found: UUID = conn.execute(query).scalar_one()
    return found
