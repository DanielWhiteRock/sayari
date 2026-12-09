"""Request and response bodies of the admin API."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from docpipe.domain.config_models import GoldenCase, NewTier, RulerPattern
from docpipe.domain.enums import ConfigStatus, NlpConfidence, PromptKind

Strict = ConfigDict(extra="forbid")


class PromptBody(BaseModel):
    model_config = Strict

    name: Annotated[str, Field(pattern=r"^[a-z0-9_]{1,64}$")]
    kind: PromptKind
    template: Annotated[str, Field(min_length=1, max_length=50_000)]


class PromptDraft(BaseModel):
    id: UUID
    name: str
    kind: PromptKind
    version: int
    status: ConfigStatus


class PatternBody(BaseModel):
    model_config = Strict

    label: Annotated[str, Field(pattern=r"^[A-Z_]{1,32}$")]
    pattern: list[dict[str, object]] | str
    confidence: NlpConfidence

    def to_domain(self) -> RulerPattern:
        return RulerPattern(label=self.label, pattern=self.pattern, confidence=self.confidence)


class RulesetBody(BaseModel):
    model_config = Strict

    add: Annotated[list[PatternBody], Field(max_length=5000)] = []
    remove_ids: Annotated[list[UUID], Field(max_length=5000)] = []


class RulesetDraft(BaseModel):
    version: int
    status: ConfigStatus
    pattern_count: int


class TierBody(NewTier):
    batch_size: int = Field(ge=1, le=100)


class LadderBody(BaseModel):
    model_config = Strict

    tiers: Annotated[list[TierBody], Field(min_length=1, max_length=10)]


class LadderDraft(BaseModel):
    version: int
    status: ConfigStatus
    tier_count: int


class GoldenBody(BaseModel):
    model_config = Strict

    cases: Annotated[list[GoldenCase], Field(min_length=1, max_length=1000)]


class EvaluationBody(BaseModel):
    model_config = Strict

    kind: Literal["prompt", "ruleset", "ladder"]
    version: Annotated[str, Field(min_length=1, max_length=100)]
    activate: bool = False


class GoldenResult(BaseModel):
    upserted: int
