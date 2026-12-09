"""The configuration an evaluation scores: the active one with the draft swapped in."""

from uuid import UUID

from docpipe.application.evaluation.models import Kind
from docpipe.domain.base import Frozen
from docpipe.domain.config_models import Ladder, NewTier, PromptVersion, Ruleset
from docpipe.domain.enums import ConfigStatus, PromptKind
from docpipe.domain.errors import InvalidConfig
from docpipe.domain.repositories import Transaction

JUDGE_PROMPT_NAME = "judge_v1"
CREATED_BY = "evaluation"


class Candidate(Frozen):
    kind: Kind
    version: str
    status: ConfigStatus
    ruleset: Ruleset
    ladder: Ladder
    templates: dict[int, str]  # tier level -> prompt template
    prompt_versions: dict[str, int]  # prompt name -> version used by the ladder
    prompt: PromptVersion | None  # the draft, for kind "prompt"
    judge_prompt: PromptVersion | None

    @property
    def is_judge(self) -> bool:
        return self.prompt is not None and self.prompt.kind is PromptKind.JUDGE

    @property
    def uses_llm(self) -> bool:
        return self.kind != "ruleset"

    @property
    def versions(self) -> dict[str, object]:
        return {
            "ruleset": self.ruleset.version,
            "ladder": self.ladder.version,
            "prompts": self.prompt_versions,
        }


def _number(kind: str, value: str) -> int:
    if not value.isdecimal():
        raise InvalidConfig(f"{kind} version must be a number, got {value!r}")
    return int(value)


def _find_prompt(tx: Transaction, value: str) -> PromptVersion:
    """A prompt by id, or by `name:version`."""
    name, colon, version = value.rpartition(":")
    if colon and version.isdecimal():
        return tx.config.prompt_by_version(name, int(version))
    try:
        return tx.config.prompt(UUID(value))
    except ValueError:
        raise InvalidConfig("a prompt is named by its id or as name:version") from None


def _judge_prompt(tx: Transaction) -> PromptVersion | None:
    try:
        return tx.config.active_prompt(JUDGE_PROMPT_NAME)
    except LookupError:
        return None


def load_candidate(tx: Transaction, kind: Kind, value: str) -> Candidate:
    """Raises InvalidConfig if the named version does not exist."""
    try:
        return _load(tx, kind, value)
    except LookupError as error:
        raise InvalidConfig(str(error)) from None


def _load(tx: Transaction, kind: Kind, value: str) -> Candidate:
    ruleset, ladder = tx.config.active_ruleset(), tx.config.active_ladder()
    draft: PromptVersion | None = None
    if kind == "ruleset":
        version = _number(kind, value)
        status = tx.config.ruleset_status(version)
        ruleset = tx.config.ruleset(version)
    elif kind == "ladder":
        version = _number(kind, value)
        status = tx.config.ladder_status(version)
        ladder = tx.config.ladder(version)
    else:
        draft = _find_prompt(tx, value)
        status = draft.status
    templates: dict[int, str] = {}
    prompt_versions: dict[str, int] = {}
    for tier in ladder.tiers:
        if tier.prompt_id is None:
            continue
        prompt = tx.config.prompt(tier.prompt_id)
        if draft is not None and draft.kind is prompt.kind and draft.name == prompt.name:
            prompt = draft
        templates[tier.level] = prompt.template
        prompt_versions[prompt.name] = prompt.version
    is_judge = draft is not None and draft.kind is PromptKind.JUDGE
    return Candidate(
        kind=kind,
        version=value,
        status=status,
        ruleset=ruleset,
        ladder=ladder,
        templates=templates,
        prompt_versions=prompt_versions,
        prompt=draft,
        judge_prompt=draft if is_judge else _judge_prompt(tx),
    )


def activate(tx: Transaction, candidate: Candidate) -> None:
    """Make the candidate live. Runs already in progress keep the versions they started with."""
    if candidate.kind == "ruleset":
        tx.config.activate_ruleset(candidate.ruleset.version)
    elif candidate.kind == "ladder":
        tx.config.activate_ladder(candidate.ladder.version)
    elif candidate.prompt is not None:
        tx.config.activate_prompt(candidate.prompt.id)
        if not candidate.is_judge:
            _point_ladder_at(tx, candidate.prompt)


def _point_ladder_at(tx: Transaction, prompt: PromptVersion) -> None:
    """Tiers name a prompt by id, so a new prompt version goes live as a new ladder version."""
    tiers = []
    for tier in tx.config.active_ladder().tiers:
        same_name = tier.prompt_id and tx.config.prompt(tier.prompt_id).name == prompt.name
        fields = tier.model_dump()
        tiers.append(NewTier(**{**fields, "prompt_id": prompt.id if same_name else tier.prompt_id}))
    tx.config.activate_ladder(tx.config.create_ladder_draft(tiers, CREATED_BY).version)
