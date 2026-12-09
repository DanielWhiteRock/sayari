"""Configuration models: ladders, rulesets and prompts."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from docpipe.domain.config_models import Ladder, RulerPattern, Ruleset, Tier
from docpipe.domain.enums import ContextScope, NlpConfidence


def tier(level: int, threshold: float = 0.8) -> Tier:
    if level == 0:
        return Tier(
            level=0,
            model=None,
            prompt_id=None,
            context_scope=ContextScope.NONE,
            accept_threshold=1.0,
            batch_size=50,
        )
    return Tier(
        level=level,
        model="claude-haiku-5-5",
        prompt_id=uuid4(),
        context_scope=ContextScope.SENTENCE,
        accept_threshold=threshold,
        batch_size=20,
    )


def test_ladder_levels_are_contiguous_from_zero() -> None:
    with pytest.raises(ValidationError):
        Ladder(version=1, tiers=[tier(0), tier(2)])


def test_ladder_must_start_at_zero() -> None:
    with pytest.raises(ValidationError):
        Ladder(version=1, tiers=[tier(1), tier(2)])


def test_ladder_needs_at_least_one_tier() -> None:
    with pytest.raises(ValidationError):
        Ladder(version=1, tiers=[])


def test_ladder_sorts_tiers_by_level() -> None:
    ladder = Ladder(version=1, tiers=[tier(2), tier(0), tier(1)])
    assert [item.level for item in ladder.tiers] == [0, 1, 2]


def test_ladder_top_level_and_lookup() -> None:
    ladder = Ladder(version=3, tiers=[tier(0), tier(1), tier(2), tier(3)])
    assert ladder.top_level == 3
    assert ladder.tier(2) is not None and ladder.tier(2).level == 2  # type: ignore[union-attr]
    assert ladder.tier(9) is None


def test_llm_tier_requires_model_and_prompt() -> None:
    with pytest.raises(ValidationError):
        Tier(
            level=1,
            model=None,
            prompt_id=None,
            context_scope=ContextScope.SENTENCE,
            accept_threshold=0.8,
            batch_size=20,
        )


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_tier_threshold_is_a_probability(threshold: float) -> None:
    with pytest.raises(ValidationError):
        tier(1, threshold)


def test_tier_batch_size_is_positive() -> None:
    with pytest.raises(ValidationError):
        Tier(
            level=0,
            model=None,
            prompt_id=None,
            context_scope=ContextScope.NONE,
            accept_threshold=1.0,
            batch_size=0,
        )


def test_ruler_pattern_accepts_phrase_or_token_pattern() -> None:
    phrase = RulerPattern(label="ORG", pattern="Acme Corp", confidence=NlpConfidence.HIGH)
    tokens = RulerPattern(
        label="PERCENT",
        pattern=[{"LIKE_NUM": True}, {"ORTH": "%"}],
        confidence=NlpConfidence.HIGH,
    )
    assert phrase.pattern == "Acme Corp"
    assert isinstance(tokens.pattern, list) and len(tokens.pattern) == 2


def test_ruler_pattern_rejects_empty_label() -> None:
    with pytest.raises(ValidationError):
        RulerPattern(label="", pattern="x", confidence=NlpConfidence.HIGH)


def test_ruler_pattern_rejects_empty_pattern() -> None:
    with pytest.raises(ValidationError):
        RulerPattern(label="ORG", pattern=[], confidence=NlpConfidence.HIGH)


def test_ruleset_version_is_positive() -> None:
    with pytest.raises(ValidationError):
        Ruleset(version=0, patterns=[])
