"""Edges of the configuration models: ladder lookups, tier rules, patterns and drafts."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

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
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage


def tier(level: int, **overrides: object) -> Tier:
    fields: dict[str, object] = {
        "level": level,
        "model": None if level == 0 else "claude-x",
        "prompt_id": None if level == 0 else uuid4(),
        "context_scope": ContextScope.NONE if level == 0 else ContextScope.SENTENCE,
        "accept_threshold": 0.8,
        "batch_size": 20,
    }
    return Tier.model_validate(fields | overrides)


def prompt(**overrides: object) -> PromptVersion:
    fields: dict[str, object] = {
        "id": uuid4(),
        "name": "classify_v1",
        "kind": "classification",
        "version": 1,
        "template": "Classify.",
        "status": "active",
    }
    return PromptVersion.model_validate(fields | overrides)


LADDER = Ladder(version=1, tiers=[tier(0), tier(1), tier(2)])


@pytest.mark.parametrize("level", [0, 1, 2])
def test_ladder_lookup_returns_the_tier_of_that_level(level: int) -> None:
    found = LADDER.tier(level)
    assert found is not None and found.level == level


@pytest.mark.parametrize("level", [-1, -3, 3, 100])
def test_ladder_lookup_outside_the_ladder_finds_nothing(level: int) -> None:
    assert LADDER.tier(level) is None


def test_lookup_goes_by_level_even_when_tiers_were_given_out_of_order() -> None:
    shuffled = Ladder(version=1, tiers=[tier(2, model="top"), tier(0), tier(1, model="first")])
    first, top = shuffled.tier(1), shuffled.tier(2)
    assert first is not None and top is not None
    assert (first.model, top.model, shuffled.top_level) == ("first", "top", 2)


def test_a_rules_only_ladder_tops_out_at_level_zero() -> None:
    assert Ladder(version=1, tiers=[tier(0)]).top_level == 0


def test_two_tiers_on_the_same_level_are_rejected() -> None:
    with pytest.raises(ValidationError, match="no gaps"):
        Ladder(version=1, tiers=[tier(0), tier(1), tier(1)])


def test_a_ladder_version_starts_at_one() -> None:
    with pytest.raises(ValidationError):
        Ladder(version=0, tiers=[tier(0)])


@pytest.mark.parametrize(
    "missing",
    [{"model": None}, {"prompt_id": None}, {"model": None, "prompt_id": None}],
)
def test_an_llm_tier_needs_both_a_model_and_a_prompt(missing: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="tiers above 0 need a model and a prompt"):
        tier(1, **missing)


def test_the_rules_tier_needs_neither_model_nor_prompt_but_may_name_them() -> None:
    assert tier(0).model is None and tier(0).prompt_id is None
    assert tier(0, model="unused").model == "unused"


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_a_threshold_may_sit_at_either_end_of_the_range(threshold: float) -> None:
    assert tier(1, accept_threshold=threshold).accept_threshold == threshold


@pytest.mark.parametrize("bad", [{"batch_size": -1}, {"context_scope": "page"}])
def test_a_tier_rejects_a_negative_batch_and_an_unknown_scope(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        tier(1, **bad)


def test_a_tier_cannot_sit_below_the_rules_level() -> None:
    with pytest.raises(ValidationError):
        tier(-1)


def test_a_new_tier_and_a_stored_tier_have_the_same_fields() -> None:
    draft = NewTier.model_validate(tier(1).model_dump())
    assert Tier(**draft.model_dump()).model_dump() == draft.model_dump()


def test_a_prompt_parses_its_kind_and_status() -> None:
    judge = prompt(kind="judge", status="draft")
    assert (judge.kind, judge.status) == (PromptKind.JUDGE, ConfigStatus.DRAFT)


@pytest.mark.parametrize("bad", [{"version": 0}, {"kind": "summary"}, {"status": "live"}])
def test_a_prompt_rejects_version_zero_and_unknown_kinds_or_statuses(
    bad: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        prompt(**bad)


def test_an_empty_phrase_is_not_a_pattern() -> None:
    with pytest.raises(ValidationError, match="pattern must not be empty"):
        RulerPattern(label="ORG", pattern="", confidence=NlpConfidence.HIGH)


def test_a_new_pattern_has_no_id_until_it_is_stored() -> None:
    assert RulerPattern(label="ORG", pattern="Acme", confidence=NlpConfidence.HIGH).id is None


def test_a_pattern_parses_its_band_and_rejects_an_unknown_one() -> None:
    parsed = RulerPattern.model_validate({"label": "ORG", "pattern": "Acme", "confidence": "low"})
    assert parsed.confidence is NlpConfidence.LOW
    with pytest.raises(ValidationError):
        RulerPattern.model_validate({"label": "ORG", "pattern": "Acme", "confidence": "certain"})


def test_a_token_pattern_keeps_its_nested_structure() -> None:
    raw = [{"LOWER": {"IN": ["inc", "ltd"]}}, {"TEXT": {"REGEX": "^[A-Z]"}, "OP": "+"}]
    parsed = RulerPattern.model_validate({"label": "ORG", "pattern": raw, "confidence": "high"})
    assert parsed.pattern == raw


def test_a_ruleset_may_be_empty_and_keeps_pattern_order() -> None:
    names = ["Zeta", "Alpha", "Mid"]
    patterns = [RulerPattern(label="ORG", pattern=n, confidence=NlpConfidence.HIGH) for n in names]
    assert Ruleset(version=1, patterns=[]).patterns == []
    assert [item.pattern for item in Ruleset(version=2, patterns=patterns).patterns] == names


def test_changes_default_to_nothing_added_and_nothing_removed() -> None:
    first, second = RulesetChanges(), RulesetChanges()
    assert (first.add, first.remove_ids) == ([], [])
    assert first.add is not second.add, "each draft gets its own lists"


def test_changes_reject_an_id_that_is_not_a_uuid() -> None:
    with pytest.raises(ValidationError):
        RulesetChanges.model_validate({"remove_ids": ["not-a-uuid"]})


def test_a_golden_case_parses_its_stage_and_rejects_an_unknown_one() -> None:
    fields = {"dataset": "default", "target_stage": "extraction", "text": "t", "expected": {}}
    case = GoldenCase.model_validate(fields)
    assert (case.target_stage, case.id) == (Stage.EXTRACTION, None)
    with pytest.raises(ValidationError):
        GoldenCase.model_validate(fields | {"target_stage": "judging"})
