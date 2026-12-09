"""Team-editable configuration: prompts, entity ruler patterns, tiers, golden cases."""

from typing import Self
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from docpipe.domain.base import Frozen
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage


class PromptVersion(Frozen):
    id: UUID
    name: str
    kind: PromptKind
    version: int = Field(ge=1)
    template: str
    status: ConfigStatus


class RulerPattern(Frozen):
    """One spaCy entity ruler pattern and the confidence band it assigns."""

    id: UUID | None = None
    label: str = Field(min_length=1)
    pattern: list[dict[str, object]] | str
    confidence: NlpConfidence

    @field_validator("pattern")
    @classmethod
    def pattern_is_not_empty(cls, value: list[dict[str, object]] | str) -> object:
        if not value:
            raise ValueError("pattern must not be empty")
        return value


class Ruleset(Frozen):
    version: int = Field(ge=1)
    patterns: list[RulerPattern]


class RulesetChanges(Frozen):
    """A draft ruleset is the active one plus these changes."""

    add: list[RulerPattern] = Field(default_factory=list)
    remove_ids: list[UUID] = Field(default_factory=list)


class NewTier(Frozen):
    level: int = Field(ge=0)
    model: str | None
    prompt_id: UUID | None
    context_scope: ContextScope
    accept_threshold: float = Field(ge=0.0, le=1.0)
    batch_size: int = Field(ge=1)

    @model_validator(mode="after")
    def llm_tiers_name_a_model_and_prompt(self) -> Self:
        if self.level > 0 and (self.model is None or self.prompt_id is None):
            raise ValueError("tiers above 0 need a model and a prompt")
        return self


class Tier(NewTier):
    pass


class Ladder(Frozen):
    """The escalation ladder: tier 0 is rules, higher tiers cost more."""

    version: int = Field(ge=1)
    tiers: list[Tier] = Field(min_length=1)

    @field_validator("tiers")
    @classmethod
    def levels_are_contiguous(cls, tiers: list[Tier]) -> list[Tier]:
        ordered = sorted(tiers, key=lambda item: item.level)
        if [item.level for item in ordered] != list(range(len(ordered))):
            raise ValueError("tier levels must be 0, 1, 2, ... with no gaps")
        return ordered

    @property
    def top_level(self) -> int:
        return self.tiers[-1].level

    def tier(self, level: int) -> Tier | None:
        return self.tiers[level] if 0 <= level < len(self.tiers) else None


class GoldenCase(Frozen):
    id: UUID | None = None
    dataset: str
    target_stage: Stage
    text: str
    expected: dict[str, object]
