"""Which configuration an evaluation scores, and what going live changes.

A candidate is the active configuration with exactly one thing swapped for the draft.
These tests use an in-memory configuration store, so they say what the evaluation asks
of the store rather than how Postgres answers.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast
from uuid import UUID, uuid4

import pytest

from docpipe.application.evaluation.candidate import Candidate, activate, load_candidate
from docpipe.domain.config_models import (
    GoldenCase,
    Ladder,
    NewTier,
    PromptVersion,
    RulerPattern,
    Ruleset,
    Tier,
)
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage
from docpipe.domain.errors import InvalidConfig
from docpipe.domain.repositories import Transaction, UnitOfWork

ACTIVE, DRAFT, RETIRED = ConfigStatus.ACTIVE, ConfigStatus.DRAFT, ConfigStatus.RETIRED


def prompt(name: str, version: int, status: ConfigStatus, kind: PromptKind) -> PromptVersion:
    return PromptVersion(
        id=uuid4(), name=name, kind=kind, version=version,
        template=f"{name} v{version} template", status=status,
    )  # fmt: skip


def tier(level: int, prompt_id: UUID | None, batch_size: int = 10) -> Tier:
    return Tier(
        level=level,
        model=f"model-{level}" if level else None,
        prompt_id=prompt_id,
        context_scope=ContextScope.SENTENCE if level else ContextScope.NONE,
        accept_threshold=0.8 if level else 1.0,
        batch_size=batch_size,
    )


class MemoryConfig:
    """The part of the configuration repository an evaluation uses, kept in dictionaries."""

    def __init__(self) -> None:
        classify = prompt("classify_v1", 1, ACTIVE, PromptKind.CLASSIFICATION)
        review = prompt("review_v1", 1, ACTIVE, PromptKind.CLASSIFICATION)
        self.prompts = {item.id: item for item in (classify, review)}
        word = RulerPattern(label="ORG", pattern="Acme", confidence=NlpConfidence.HIGH)
        self.rulesets = {1: Ruleset(version=1, patterns=[word])}
        self.ruleset_states = {1: ACTIVE}
        tiers = [tier(0, None), tier(1, classify.id), tier(2, review.id), tier(3, classify.id)]
        self.ladders = {1: Ladder(version=1, tiers=tiers)}
        self.ladder_states = {1: ACTIVE}
        self.golden: list[GoldenCase] = []

    def add_prompt(self, name: str, kind: PromptKind = PromptKind.CLASSIFICATION) -> PromptVersion:
        version = 1 + max((p.version for p in self.prompts.values() if p.name == name), default=0)
        draft = prompt(name, version, DRAFT, kind)
        self.prompts[draft.id] = draft
        return draft

    def add_ruleset(self) -> Ruleset:
        version = max(self.rulesets) + 1
        self.rulesets[version] = Ruleset(version=version, patterns=[])
        self.ruleset_states[version] = DRAFT
        return self.rulesets[version]

    def active_ruleset(self) -> Ruleset:
        return self.rulesets[_active(self.ruleset_states)]

    def ruleset(self, version: int) -> Ruleset:
        return _get(self.rulesets, version, "ruleset")

    def ruleset_status(self, version: int) -> ConfigStatus:
        return _get(self.ruleset_states, version, "ruleset")

    def active_ladder(self) -> Ladder:
        return self.ladders[_active(self.ladder_states)]

    def ladder(self, version: int) -> Ladder:
        return _get(self.ladders, version, "ladder")

    def ladder_status(self, version: int) -> ConfigStatus:
        return _get(self.ladder_states, version, "ladder")

    def prompt(self, prompt_id: UUID) -> PromptVersion:
        return _get(self.prompts, prompt_id, "prompt")

    def active_prompt(self, name: str) -> PromptVersion:
        found = [p for p in self.prompts.values() if p.name == name and p.status is ACTIVE]
        if not found:
            raise LookupError(f"no active prompt {name}")
        return found[0]

    def prompt_by_version(self, name: str, version: int) -> PromptVersion:
        found = [p for p in self.prompts.values() if (p.name, p.version) == (name, version)]
        if not found:
            raise LookupError(f"no prompt {name}:{version}")
        return found[0]

    def create_ladder_draft(self, tiers: list[NewTier], created_by: str) -> Ladder:
        version = max(self.ladders) + 1
        self.ladders[version] = Ladder(
            version=version, tiers=[Tier(**item.model_dump()) for item in tiers]
        )
        self.ladder_states[version] = DRAFT
        return self.ladders[version]

    def activate_ruleset(self, version: int) -> None:
        _switch(self.ruleset_states, version)

    def activate_ladder(self, version: int) -> None:
        _switch(self.ladder_states, version)

    def activate_prompt(self, prompt_id: UUID) -> None:
        chosen = self.prompts[prompt_id]
        for key, item in self.prompts.items():
            if item.name == chosen.name and item.status is ACTIVE:
                self.prompts[key] = item.model_copy(update={"status": RETIRED})
        self.prompts[prompt_id] = chosen.model_copy(update={"status": ACTIVE})

    def golden_cases(self, dataset: str, stage: Stage) -> list[GoldenCase]:
        return [case for case in self.golden if case.target_stage is stage]


def _get[K, V](store: dict[K, V], key: K, what: str) -> V:
    if key not in store:
        raise LookupError(f"{what} {key} does not exist")
    return store[key]


def _active(states: dict[int, ConfigStatus]) -> int:
    return next(version for version, status in states.items() if status is ACTIVE)


def _switch(states: dict[int, ConfigStatus], version: int) -> None:
    states[_active(states)] = RETIRED
    states[version] = ACTIVE


class MemoryTransaction:
    def __init__(self, config: MemoryConfig) -> None:
        self.config = config


class MemoryUnitOfWork:
    def __init__(self, config: MemoryConfig) -> None:
        self.config = config

    @contextmanager
    def begin(self) -> Iterator[Transaction]:
        yield cast(Transaction, MemoryTransaction(self.config))

    def as_port(self) -> UnitOfWork:
        return cast(UnitOfWork, self)


def tx(config: MemoryConfig) -> Transaction:
    return cast(Transaction, MemoryTransaction(config))


def test_a_ruleset_candidate_is_the_draft_ruleset_on_the_active_ladder() -> None:
    config = MemoryConfig()
    draft = config.add_ruleset()
    candidate = load_candidate(tx(config), "ruleset", "2")
    assert (candidate.ruleset, candidate.ladder) == (draft, config.ladders[1])
    assert (candidate.status, candidate.uses_llm, candidate.is_judge) == (DRAFT, False, False)
    assert candidate.versions == {
        "ruleset": 2, "ladder": 1, "prompts": {"classify_v1": 1, "review_v1": 1},
    }  # fmt: skip


def test_a_ladder_candidate_brings_the_templates_of_its_own_tiers() -> None:
    config = MemoryConfig()
    review = config.active_prompt("review_v1")
    config.create_ladder_draft([NewTier(**tier(0, None).model_dump()),
                                NewTier(**tier(1, review.id).model_dump())], "test")  # fmt: skip
    candidate = load_candidate(tx(config), "ladder", "2")
    assert candidate.ladder.version == 2 and candidate.ruleset.version == 1
    assert candidate.templates == {1: "review_v1 v1 template"}
    assert candidate.prompt_versions == {"review_v1": 1} and candidate.uses_llm


@pytest.mark.parametrize("how", ["by id", "by name:version"])
def test_a_prompt_candidate_swaps_the_draft_in_wherever_that_prompt_is_used(how: str) -> None:
    config = MemoryConfig()
    draft = config.add_prompt("classify_v1")
    named = str(draft.id) if how == "by id" else "classify_v1:2"
    candidate = load_candidate(tx(config), "prompt", named)
    assert candidate.templates == {
        1: "classify_v1 v2 template",
        2: "review_v1 v1 template",
        3: "classify_v1 v2 template",
    }, "tiers 1 and 3 use the prompt under test; tier 2 keeps its own"
    assert candidate.prompt_versions == {"classify_v1": 2, "review_v1": 1}
    assert (candidate.prompt, candidate.status, candidate.version) == (draft, DRAFT, named)
    assert candidate.ladder == config.ladders[1], "the ladder itself is not changed by scoring"


def test_a_judge_prompt_candidate_is_judged_by_itself_and_leaves_the_ladder_alone() -> None:
    config = MemoryConfig()
    config.prompts.update({p.id: p for p in [prompt("judge_v1", 1, ACTIVE, PromptKind.JUDGE)]})
    draft = config.add_prompt("judge_v1", PromptKind.JUDGE)
    candidate = load_candidate(tx(config), "prompt", str(draft.id))
    assert candidate.is_judge and candidate.judge_prompt == draft
    assert candidate.templates[1] == "classify_v1 v1 template"
    other = load_candidate(tx(config), "ruleset", "1")
    assert other.judge_prompt == config.active_prompt("judge_v1") and not other.is_judge


def test_a_judge_draft_named_like_a_classification_prompt_does_not_replace_it() -> None:
    config = MemoryConfig()
    draft = config.add_prompt("classify_v1", PromptKind.JUDGE)
    candidate = load_candidate(tx(config), "prompt", str(draft.id))
    assert candidate.templates[1] == "classify_v1 v1 template"


def test_without_an_active_judge_prompt_there_is_simply_no_judge() -> None:
    assert load_candidate(tx(MemoryConfig()), "ladder", "1").judge_prompt is None


def test_an_active_version_can_be_loaded_and_says_that_it_is_active() -> None:
    candidate = load_candidate(tx(MemoryConfig()), "ruleset", "1")
    assert candidate.status is ACTIVE


@pytest.mark.parametrize(
    ("kind", "value", "message"),
    [
        ("ruleset", "two", "version must be a number"),
        ("ruleset", "-1", "version must be a number"),
        ("ladder", "1.0", "version must be a number"),
        ("ladder", "", "version must be a number"),
        ("ruleset", "7", "ruleset 7 does not exist"),
        ("ladder", "7", "ladder 7 does not exist"),
        ("prompt", "classify_v1:9", "no prompt classify_v1:9"),
        ("prompt", "classify_v1:latest", "named by its id or as name:version"),
        ("prompt", "classify_v1", "named by its id or as name:version"),
        ("prompt", "00000000-0000-0000-0000-000000000000", "does not exist"),
    ],
)
def test_a_candidate_that_cannot_be_found_is_an_invalid_configuration(
    kind: str, value: str, message: str
) -> None:
    with pytest.raises(InvalidConfig, match=message):
        load_candidate(tx(MemoryConfig()), kind, value)  # type: ignore[arg-type]


def loaded(config: MemoryConfig, kind: str, value: str) -> Candidate:
    return load_candidate(tx(config), kind, value)  # type: ignore[arg-type]


def test_activating_a_ruleset_or_a_ladder_switches_only_that_one_thing() -> None:
    config = MemoryConfig()
    config.add_ruleset()
    activate(tx(config), loaded(config, "ruleset", "2"))
    assert config.ruleset_states == {1: RETIRED, 2: ACTIVE} and config.ladder_states == {1: ACTIVE}
    config.create_ladder_draft([NewTier(**tier(0, None).model_dump())], "test")
    activate(tx(config), loaded(config, "ladder", "2"))
    assert config.ladder_states == {1: RETIRED, 2: ACTIVE}
    assert config.ruleset_states == {1: RETIRED, 2: ACTIVE}


def test_activating_a_prompt_goes_live_through_a_new_ladder_that_points_at_it() -> None:
    config = MemoryConfig()
    review = config.active_prompt("review_v1")
    draft = config.add_prompt("classify_v1")
    activate(tx(config), loaded(config, "prompt", str(draft.id)))
    assert config.prompts[draft.id].status is ACTIVE
    assert config.ladder_states == {1: RETIRED, 2: ACTIVE}
    live = config.active_ladder()
    assert [item.prompt_id for item in live.tiers] == [None, draft.id, review.id, draft.id]
    old = config.ladders[1]
    unchanged = {"level", "model", "context_scope", "accept_threshold", "batch_size"}
    assert [t.model_dump(include=unchanged) for t in live.tiers] == [
        t.model_dump(include=unchanged) for t in old.tiers
    ], "only the prompt of a tier changes"
    assert [item.status for item in config.prompts.values() if item.name == "classify_v1"] == [
        RETIRED,
        ACTIVE,
    ]


def test_activating_a_judge_prompt_does_not_touch_the_ladder() -> None:
    config = MemoryConfig()
    draft = config.add_prompt("judge_v1", PromptKind.JUDGE)
    activate(tx(config), loaded(config, "prompt", str(draft.id)))
    assert config.prompts[draft.id].status is ACTIVE
    assert config.ladder_states == {1: ACTIVE} and len(config.ladders) == 1
