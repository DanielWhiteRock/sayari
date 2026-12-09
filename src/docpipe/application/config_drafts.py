"""Creating drafts of the team-editable configuration. A draft changes nothing until activated."""

from collections.abc import Callable, Sequence
from uuid import UUID

from pydantic import ValidationError

from docpipe.domain.base import Frozen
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
from docpipe.domain.enums import PromptKind
from docpipe.domain.errors import InvalidConfig
from docpipe.domain.golden import validate_golden_case
from docpipe.domain.repositories import Transaction, UnitOfWork

PatternValidator = Callable[[Sequence[RulerPattern]], None]
CREATED_BY = "admin"


class TierView(Tier):
    prompt_name: str | None
    prompt_version: int | None


class LadderView(Frozen):
    version: int
    tiers: list[TierView]


class ConfigView(Frozen):
    """The active ruleset and ladder, with the ids a draft refers to."""

    ruleset: Ruleset
    ladder: LadderView


class GetActiveConfig:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self) -> ConfigView:
        with self._uow.begin() as tx:
            ladder = tx.config.active_ladder()
            tiers = [self._view(tx, tier) for tier in ladder.tiers]
            return ConfigView(
                ruleset=tx.config.active_ruleset(),
                ladder=LadderView(version=ladder.version, tiers=tiers),
            )

    @staticmethod
    def _view(tx: Transaction, tier: Tier) -> TierView:
        prompt = tx.config.prompt(tier.prompt_id) if tier.prompt_id else None
        return TierView(
            **tier.model_dump(),
            prompt_name=prompt.name if prompt else None,
            prompt_version=prompt.version if prompt else None,
        )


class CreatePromptDraft:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, name: str, kind: PromptKind, template: str) -> PromptVersion:
        with self._uow.begin() as tx:
            return tx.config.create_prompt_draft(name, kind, template, CREATED_BY)


class CreateRulesetDraft:
    def __init__(self, uow: UnitOfWork, validate: PatternValidator) -> None:
        self._uow = uow
        self._validate = validate

    def execute(self, changes: RulesetChanges) -> Ruleset:
        """The active ruleset plus the changes, stored only if every pattern is valid."""
        with self._uow.begin() as tx:
            removed = set(changes.remove_ids)
            kept = [item for item in tx.config.active_ruleset().patterns if item.id not in removed]
            if not kept and not changes.add:
                raise InvalidConfig("a ruleset needs at least one pattern")
            try:
                self._validate([*kept, *changes.add])
            except ValueError as error:
                raise InvalidConfig(str(error)) from None
            return tx.config.create_ruleset_draft(changes, CREATED_BY)


class CreateLadderDraft:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, tiers: Sequence[NewTier]) -> Ladder:
        with self._uow.begin() as tx:
            for tier in tiers:
                if tier.prompt_id is not None:
                    self._check_prompt(tx, tier.level, tier.prompt_id)
            try:
                return tx.config.create_ladder_draft(tiers, CREATED_BY)
            except ValidationError as error:
                problems = "; ".join(item["msg"] for item in error.errors())
                raise InvalidConfig(f"invalid ladder: {problems}") from None

    @staticmethod
    def _check_prompt(tx: Transaction, level: int, prompt_id: UUID) -> None:
        try:
            prompt = tx.config.prompt(prompt_id)
        except LookupError:
            raise InvalidConfig(f"tier {level}: prompt {prompt_id} does not exist") from None
        if prompt.kind is not PromptKind.CLASSIFICATION:
            raise InvalidConfig(f"tier {level}: the prompt must be of kind classification")


class UpsertGoldenCases:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def execute(self, cases: Sequence[GoldenCase]) -> int:
        """Add or change golden cases. All are checked before any is written."""
        for case in cases:
            validate_golden_case(case)
        with self._uow.begin() as tx:
            return tx.config.upsert_golden_cases(cases)
