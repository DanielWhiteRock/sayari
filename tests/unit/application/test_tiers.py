"""Tier decisions: rule labels at tier 0 and accept / escalate / review above it."""

from uuid import uuid4

import pytest

from docpipe.application.tiers import TokenOutcome, decide_token_outcome
from docpipe.domain.config_models import Ladder, Tier
from docpipe.domain.entities import TokenClassification
from docpipe.domain.enums import Category, ContextScope
from docpipe.domain.tiers import tier0_category
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES

PROMPT = uuid4()


def tier(level: int, threshold: float) -> Tier:
    return Tier(
        level=level,
        model=None if level == 0 else "m",
        prompt_id=None if level == 0 else PROMPT,
        context_scope=ContextScope.NONE if level == 0 else ContextScope.SENTENCE,
        accept_threshold=threshold,
        batch_size=10,
    )


LADDER = Ladder(version=1, tiers=[tier(0, 1.0), tier(1, 0.8), tier(2, 0.8), tier(3, 0.7)])


def result(confidence: float) -> TokenClassification:
    return TokenClassification(
        token_id=uuid4(), classification=Category.PERSON, confidence=confidence, reasoning="r"
    )


def test_org_becomes_company() -> None:
    assert tier0_category("ORG") is Category.COMPANY


@pytest.mark.parametrize("label", ["PERSON", "ADDRESS", "MONEY", "PERCENT", "DATE", "CARDINAL"])
def test_a_category_name_maps_to_itself(label: str) -> None:
    assert tier0_category(label) is Category(label)


@pytest.mark.parametrize("label", ["", "org", "MISC", "SOMETHING_ELSE", "Person"])
def test_anything_else_is_unknown(label: str) -> None:
    assert tier0_category(label) is Category.UNKNOWN


def test_every_spacy_default_label_maps_to_a_real_category() -> None:
    mapped = {tier0_category(label) for label in SPACY_DEFAULT_TYPES - {"MISC"}}
    assert Category.UNKNOWN not in mapped and len(mapped) == 18
    assert tier0_category("MISC") is Category.UNKNOWN, "a candidate is never labelled by rule"


@pytest.mark.parametrize(
    ("confidence", "level", "outcome"),
    [
        (0.95, 1, TokenOutcome.CLASSIFIED),
        (0.80, 1, TokenOutcome.CLASSIFIED),
        (0.7999, 1, TokenOutcome.ESCALATE),
        (0.0, 2, TokenOutcome.ESCALATE),
        (0.70, 3, TokenOutcome.CLASSIFIED),
        (0.69, 3, TokenOutcome.NEEDS_REVIEW),
        (1.0, 0, TokenOutcome.CLASSIFIED),
        (0.99, 0, TokenOutcome.ESCALATE),
    ],
)
def test_outcome_by_confidence_and_tier(
    confidence: float, level: int, outcome: TokenOutcome
) -> None:
    assert decide_token_outcome(result(confidence), level, LADDER) is outcome


@pytest.mark.parametrize(
    ("level", "outcome"),
    [(1, TokenOutcome.ESCALATE), (2, TokenOutcome.ESCALATE), (3, TokenOutcome.NEEDS_REVIEW)],
)
def test_missing_result_escalates_until_the_top(level: int, outcome: TokenOutcome) -> None:
    assert decide_token_outcome(None, level, LADDER) is outcome


def test_tier_beyond_the_ladder_needs_review() -> None:
    assert decide_token_outcome(result(1.0), 7, LADDER) is TokenOutcome.NEEDS_REVIEW


def test_single_tier_ladder_never_escalates() -> None:
    only_rules = Ladder(version=1, tiers=[tier(0, 1.0)])
    assert decide_token_outcome(None, 0, only_rules) is TokenOutcome.NEEDS_REVIEW


def test_a_confident_not_entity_answer_is_a_decision_not_a_review_case() -> None:
    ladder = Ladder(version=1, tiers=[tier(0, 1.0), tier(1, 0.8)])
    rejected = TokenClassification(
        token_id=uuid4(), classification=Category.NOT_ENTITY, confidence=0.95, reasoning="a role"
    )
    assert decide_token_outcome(rejected, 1, ladder) is TokenOutcome.CLASSIFIED
