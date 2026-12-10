"""Versioned configuration: rulesets, ladders, prompts and the golden set."""

from collections.abc import Sequence
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import Connection, Row, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from docpipe.domain.config_models import (
    GoldenCase,
    Ladder,
    NewTier,
    PromptVersion,
    RulerPattern,
    Ruleset,
    RulesetChanges,
    Tier,
)
from docpipe.domain.enums import ConfigStatus, PromptKind, Stage
from docpipe.infrastructure.db import config_writer as writer
from docpipe.infrastructure.db import tables as t

ACTIVE = ConfigStatus.ACTIVE.value
RETIRED = ConfigStatus.RETIRED.value


def to_prompt(row: Row[tuple[object, ...]]) -> PromptVersion:
    return PromptVersion(
        id=row.id,
        name=row.name,
        kind=row.kind,
        version=row.version,
        template=row.template,
        status=row.status,
    )


def golden_id(case: GoldenCase) -> UUID:
    """Stable id for a golden case without one, so re-seeding does not duplicate it.

    One extraction case per text; one classification case per text and token.
    """
    if case.id:
        return case.id
    token = case.expected.get("token", "") if case.target_stage is Stage.CLASSIFICATION else ""
    key = f"{case.dataset}|{case.target_stage}|{case.text}"
    return uuid5(NAMESPACE_URL, f"{key}|{token}" if token else key)


class SqlConfigRepository:
    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def active_ruleset(self) -> Ruleset:
        patterns = t.entity_ruler_patterns
        query = select(func.max(patterns.c.ruleset_version)).where(patterns.c.status == ACTIVE)
        version = self._conn.execute(query).scalar_one()
        if version is None:
            raise LookupError("no active ruleset")
        return self.ruleset(version)

    def ruleset(self, version: int) -> Ruleset:
        patterns = t.entity_ruler_patterns
        query = (
            select(patterns)
            .where(patterns.c.ruleset_version == version)
            .order_by(patterns.c.created_at, patterns.c.id)
        )
        rows = self._conn.execute(query).all()
        items = [
            RulerPattern(id=row.id, label=row.label, pattern=row.pattern, confidence=row.confidence)
            for row in rows
        ]
        return Ruleset(version=version, patterns=items)

    def active_ladder(self) -> Ladder:
        tiers = t.escalation_tiers
        query = select(func.max(tiers.c.ladder_version)).where(tiers.c.status == ACTIVE)
        version = self._conn.execute(query).scalar_one()
        if version is None:
            raise LookupError("no active ladder")
        return self.ladder(version)

    def ladder(self, version: int) -> Ladder:
        tiers = t.escalation_tiers
        rows = self._conn.execute(select(tiers).where(tiers.c.ladder_version == version)).all()
        if not rows:
            raise LookupError(f"ladder version {version} does not exist")
        items = [
            Tier(
                level=row.level,
                model=row.model,
                prompt_id=row.prompt_id,
                context_scope=row.context_scope,
                accept_threshold=row.accept_threshold,
                batch_size=row.batch_size,
            )
            for row in rows
        ]
        return Ladder(version=version, tiers=items)

    def prompt(self, prompt_id: UUID) -> PromptVersion:
        row = self._conn.execute(select(t.prompts).where(t.prompts.c.id == prompt_id)).first()
        if row is None:
            raise LookupError(f"prompt {prompt_id} does not exist")
        return to_prompt(row)

    def active_prompt(self, name: str) -> PromptVersion:
        query = select(t.prompts).where(t.prompts.c.name == name, t.prompts.c.status == ACTIVE)
        row = self._conn.execute(query).first()
        if row is None:
            raise LookupError(f"no active prompt named {name!r}")
        return to_prompt(row)

    def prompt_by_version(self, name: str, version: int) -> PromptVersion:
        query = select(t.prompts).where(t.prompts.c.name == name, t.prompts.c.version == version)
        row = self._conn.execute(query).first()
        if row is None:
            raise LookupError(f"prompt {name!r} has no version {version}")
        return to_prompt(row)

    def ruleset_status(self, version: int) -> ConfigStatus:
        patterns = t.entity_ruler_patterns
        query = select(patterns.c.status).where(patterns.c.ruleset_version == version).limit(1)
        status = self._conn.execute(query).scalar_one_or_none()
        if status is None:
            raise LookupError(f"ruleset version {version} does not exist")
        return ConfigStatus(status)

    def ladder_status(self, version: int) -> ConfigStatus:
        tiers = t.escalation_tiers
        query = select(tiers.c.status).where(tiers.c.ladder_version == version).limit(1)
        status = self._conn.execute(query).scalar_one_or_none()
        if status is None:
            raise LookupError(f"ladder version {version} does not exist")
        return ConfigStatus(status)

    def create_prompt_draft(
        self, name: str, kind: PromptKind, template: str, created_by: str
    ) -> PromptVersion:
        writer.lock_kind(self._conn, "prompt")
        version = writer.max_prompt_version(self._conn, name) + 1
        return writer.insert_prompt(
            self._conn, name, kind, version, template, ConfigStatus.DRAFT, created_by
        )

    def create_ruleset_draft(self, changes: RulesetChanges, created_by: str) -> Ruleset:
        writer.lock_kind(self._conn, "ruleset")
        removed = set(changes.remove_ids)
        kept = [item for item in self.active_ruleset().patterns if item.id not in removed]
        version = writer.max_ruleset_version(self._conn) + 1
        writer.insert_ruleset(
            self._conn, version, [*kept, *changes.add], ConfigStatus.DRAFT, created_by
        )
        return self.ruleset(version)

    def create_ladder_draft(self, tiers: Sequence[NewTier], created_by: str) -> Ladder:
        writer.lock_kind(self._conn, "ladder")
        version = writer.max_ladder_version(self._conn) + 1
        Ladder(version=version, tiers=[Tier(**tier.model_dump()) for tier in tiers])
        writer.insert_ladder(self._conn, version, tiers, ConfigStatus.DRAFT)
        return self.ladder(version)

    def activate_prompt(self, prompt_id: UUID) -> None:
        writer.lock_kind(self._conn, "prompt")
        target = self.prompt(prompt_id)
        prompts = t.prompts
        self._conn.execute(
            update(prompts)
            .where(prompts.c.name == target.name, prompts.c.status == ACTIVE)
            .values(status=RETIRED)
        )
        self._conn.execute(update(prompts).where(prompts.c.id == prompt_id).values(status=ACTIVE))

    def activate_ruleset(self, version: int) -> None:
        writer.lock_kind(self._conn, "ruleset")
        patterns = t.entity_ruler_patterns
        exists = select(func.count()).where(patterns.c.ruleset_version == version)
        if self._conn.execute(exists).scalar_one() == 0:
            raise LookupError(f"ruleset version {version} does not exist")
        self._conn.execute(
            update(patterns).where(patterns.c.status == ACTIVE).values(status=RETIRED)
        )
        self._conn.execute(
            update(patterns).where(patterns.c.ruleset_version == version).values(status=ACTIVE)
        )

    def activate_ladder(self, version: int) -> None:
        writer.lock_kind(self._conn, "ladder")
        self.ladder(version)
        tiers = t.escalation_tiers
        self._conn.execute(update(tiers).where(tiers.c.status == ACTIVE).values(status=RETIRED))
        self._conn.execute(
            update(tiers).where(tiers.c.ladder_version == version).values(status=ACTIVE)
        )

    def golden_cases(self, dataset: str, stage: Stage) -> list[GoldenCase]:
        golden = t.golden_set
        query = (
            select(golden)
            .where(golden.c.dataset == dataset, golden.c.target_stage == stage.value)
            .order_by(golden.c.created_at, golden.c.id)
        )
        return [
            GoldenCase(
                id=row.id,
                dataset=row.dataset,
                target_stage=row.target_stage,
                text=row.text,
                expected=row.expected,
            )
            for row in self._conn.execute(query)
        ]

    def upsert_golden_cases(self, cases: Sequence[GoldenCase], created_by: str = "seed") -> int:
        for case in cases:
            statement = pg_insert(t.golden_set).values(
                id=golden_id(case),
                dataset=case.dataset,
                target_stage=case.target_stage.value,
                text=case.text,
                expected=case.expected,
                created_by=created_by,
            )
            self._conn.execute(
                statement.on_conflict_do_update(
                    index_elements=["id"],
                    set_={"expected": statement.excluded.expected, "text": statement.excluded.text},
                )
            )
        return len(cases)
