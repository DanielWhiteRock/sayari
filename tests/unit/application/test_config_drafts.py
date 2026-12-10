"""Drafting configuration: a draft is checked before it is stored and changes nothing live."""

from collections.abc import Sequence
from uuid import uuid4

import pytest

from docpipe.application.config_drafts import (
    CreateLadderDraft,
    CreatePromptDraft,
    CreateRulesetDraft,
    GetActiveConfig,
    UpsertGoldenCases,
)
from docpipe.domain.config_models import GoldenCase, NewTier, RulerPattern, RulesetChanges
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage
from docpipe.domain.errors import InvalidConfig
from tests.unit.application.conftest import World

RULES = NewTier(
    level=0,
    model=None,
    prompt_id=None,
    context_scope=ContextScope.NONE,
    accept_threshold=1.0,
    batch_size=50,
)


def llm_tier(level: int, prompt_id: object) -> NewTier:
    return NewTier.model_validate(
        {
            "level": level,
            "model": "claude-x",
            "prompt_id": prompt_id,
            "context_scope": "sentence",
            "accept_threshold": 0.8,
            "batch_size": 20,
        }
    )


def pattern(phrase: str, label: str = "ORG") -> RulerPattern:
    return RulerPattern(label=label, pattern=phrase, confidence=NlpConfidence.HIGH)


def accept_all(patterns: Sequence[RulerPattern]) -> None:
    return None


def golden(text: str, token: str) -> GoldenCase:
    expected = {"token": token, "nlp_entity_type": "ORG", "classification": "COMPANY"}
    return GoldenCase(
        dataset="default", target_stage=Stage.CLASSIFICATION, text=text, expected=expected
    )


def test_the_active_config_shows_each_llm_tier_with_its_prompts_name_and_version(
    world: World,
) -> None:
    view = GetActiveConfig(world.uow).execute()
    assert view.ladder.version == 1
    assert [(t.level, t.prompt_name, t.prompt_version) for t in view.ladder.tiers] == [
        (0, None, None),
        (1, "classify_v1", 1),
        (2, "classify_v1", 1),
        (3, "classify_v1", 1),
    ]
    assert [(t.model, t.context_scope) for t in view.ladder.tiers[:2]] == [
        (None, ContextScope.NONE),
        ("model-1", ContextScope.SENTENCE),
    ]
    assert [item.pattern for item in view.ruleset.patterns] == ["Acme Corp"]
    assert view.ruleset.patterns[0].id is not None, "a draft removes patterns by this id"


def test_the_active_config_ignores_drafts(world: World) -> None:
    CreateLadderDraft(world.uow).execute([RULES])
    CreateRulesetDraft(world.uow, accept_all).execute(RulesetChanges(add=[pattern("Globex")]))
    view = GetActiveConfig(world.uow).execute()
    assert (view.ladder.version, len(view.ladder.tiers)) == (1, 4)
    assert (view.ruleset.version, len(view.ruleset.patterns)) == (1, 1)


def test_a_prompt_draft_is_the_next_version_of_its_name_and_not_active(world: World) -> None:
    draft = CreatePromptDraft(world.uow).execute(
        "classify_v1", PromptKind.CLASSIFICATION, "Be strict."
    )
    assert (draft.name, draft.version, draft.status) == ("classify_v1", 2, ConfigStatus.DRAFT)
    assert (draft.kind, draft.template) == (PromptKind.CLASSIFICATION, "Be strict.")
    with world.uow.begin() as tx:
        assert tx.config.active_prompt("classify_v1").template == "Classify."


def test_a_prompt_draft_under_a_new_name_starts_at_version_one(world: World) -> None:
    draft = CreatePromptDraft(world.uow).execute("judge_v1", PromptKind.JUDGE, "Judge it.")
    assert (draft.version, draft.kind, draft.status) == (1, PromptKind.JUDGE, ConfigStatus.DRAFT)


def test_a_ruleset_draft_is_the_active_ruleset_minus_removed_plus_added(world: World) -> None:
    with world.uow.begin() as tx:
        seeded = tx.config.active_ruleset().patterns[0]
    assert seeded.id is not None
    changes = RulesetChanges(add=[pattern("Globex"), pattern("Initech")], remove_ids=[seeded.id])
    draft = CreateRulesetDraft(world.uow, accept_all).execute(changes)
    assert draft.version == 2
    assert [item.pattern for item in draft.patterns] == ["Globex", "Initech"]
    with world.uow.begin() as tx:
        assert tx.config.ruleset_status(2) is ConfigStatus.DRAFT
        assert tx.config.active_ruleset().version == 1


def test_the_whole_resulting_ruleset_is_validated_not_just_the_additions(world: World) -> None:
    seen: list[list[object]] = []

    def recording(patterns: Sequence[RulerPattern]) -> None:
        seen.append([item.pattern for item in patterns])

    CreateRulesetDraft(world.uow, recording).execute(RulesetChanges(add=[pattern("Globex")]))
    assert seen == [["Acme Corp", "Globex"]]


def test_a_pattern_the_validator_rejects_is_an_invalid_config_and_nothing_is_stored(
    world: World,
) -> None:
    def reject(patterns: Sequence[RulerPattern]) -> None:
        raise ValueError("pattern 1: regular expression longer than 200 characters")

    with pytest.raises(InvalidConfig, match="pattern 1: regular expression longer than 200"):
        CreateRulesetDraft(world.uow, reject).execute(RulesetChanges(add=[pattern("Globex")]))
    assert list(world.state.rulesets) == [1]


def test_a_draft_that_would_leave_no_patterns_is_refused_before_validation(world: World) -> None:
    with world.uow.begin() as tx:
        seeded = tx.config.active_ruleset().patterns[0]
    assert seeded.id is not None

    def must_not_run(patterns: Sequence[RulerPattern]) -> None:
        raise AssertionError("an empty ruleset must not reach the validator")

    with pytest.raises(InvalidConfig, match="at least one pattern"):
        CreateRulesetDraft(world.uow, must_not_run).execute(RulesetChanges(remove_ids=[seeded.id]))
    assert list(world.state.rulesets) == [1]


def test_removing_everything_is_fine_when_something_is_added(world: World) -> None:
    with world.uow.begin() as tx:
        seeded = tx.config.active_ruleset().patterns[0]
    assert seeded.id is not None
    changes = RulesetChanges(add=[pattern("Globex")], remove_ids=[seeded.id])
    draft = CreateRulesetDraft(world.uow, accept_all).execute(changes)
    assert [item.pattern for item in draft.patterns] == ["Globex"]


def test_removing_an_id_that_is_not_in_the_ruleset_removes_nothing(world: World) -> None:
    draft = CreateRulesetDraft(world.uow, accept_all).execute(RulesetChanges(remove_ids=[uuid4()]))
    assert [item.pattern for item in draft.patterns] == ["Acme Corp"]


def test_a_ladder_draft_is_stored_as_a_new_version_without_becoming_active(world: World) -> None:
    draft = CreateLadderDraft(world.uow).execute([llm_tier(1, world.prompt_id), RULES])
    assert (draft.version, [tier.level for tier in draft.tiers]) == (2, [0, 1])
    assert draft.tiers[1].model == "claude-x"
    with world.uow.begin() as tx:
        assert tx.config.ladder_status(2) is ConfigStatus.DRAFT
        assert tx.config.active_ladder().version == 1


def test_a_ladder_tier_naming_a_prompt_that_does_not_exist_is_refused(world: World) -> None:
    missing = uuid4()
    with pytest.raises(InvalidConfig, match=f"tier 1: prompt {missing} does not exist"):
        CreateLadderDraft(world.uow).execute([RULES, llm_tier(1, missing)])
    assert list(world.state.ladders) == [1]


def test_a_ladder_tier_may_not_use_a_judge_prompt(world: World) -> None:
    judge = CreatePromptDraft(world.uow).execute("judge_v1", PromptKind.JUDGE, "Judge it.")
    with pytest.raises(InvalidConfig, match="tier 2: the prompt must be of kind classification"):
        CreateLadderDraft(world.uow).execute(
            [RULES, llm_tier(1, world.prompt_id), llm_tier(2, judge.id)]
        )
    assert list(world.state.ladders) == [1]


def test_a_ladder_tier_may_use_a_classification_prompt_that_is_still_a_draft(
    world: World,
) -> None:
    draft_prompt = CreatePromptDraft(world.uow).execute(
        "classify_v1", PromptKind.CLASSIFICATION, "Be strict."
    )
    ladder = CreateLadderDraft(world.uow).execute([RULES, llm_tier(1, draft_prompt.id)])
    assert ladder.tiers[1].prompt_id == draft_prompt.id


@pytest.mark.parametrize(
    ("levels", "problem"),
    [
        ([0, 2], "tier levels must be 0, 1, 2"),
        ([1, 2], "tier levels must be 0, 1, 2"),
        ([0, 1, 1], "tier levels must be 0, 1, 2"),
        ([], "at least 1 item"),
    ],
)
def test_a_ladder_with_broken_levels_is_an_invalid_config_that_says_why(
    world: World, levels: list[int], problem: str
) -> None:
    tiers = [RULES if level == 0 else llm_tier(level, world.prompt_id) for level in levels]
    with pytest.raises(InvalidConfig, match=f"invalid ladder: .*{problem}"):
        CreateLadderDraft(world.uow).execute(tiers)
    assert list(world.state.ladders) == [1]


def test_valid_golden_cases_are_stored_and_counted(world: World) -> None:
    cases = [golden("Acme signed.", "Acme"), golden("Globex paid.", "Globex")]
    assert UpsertGoldenCases(world.uow).execute(cases) == 2
    with world.uow.begin() as tx:
        stored = tx.config.golden_cases("default", Stage.CLASSIFICATION)
    assert [case.text for case in stored] == ["Acme signed.", "Globex paid."]


def test_one_invalid_golden_case_keeps_the_whole_batch_out(world: World) -> None:
    cases = [golden("Acme signed.", "Acme"), golden("Globex paid.", "Initech")]
    with pytest.raises(InvalidConfig, match="token does not occur in the text"):
        UpsertGoldenCases(world.uow).execute(cases)
    assert world.state.golden == {}


def test_an_extraction_case_with_wrong_offsets_is_refused(world: World) -> None:
    entity = {"text": "Acme", "type": "ORG", "char_start": 1, "char_end": 5}
    case = GoldenCase(
        dataset="default",
        target_stage=Stage.EXTRACTION,
        text="Acme signed.",
        expected={"entities": [entity]},
    )
    with pytest.raises(InvalidConfig, match="offsets 1-5 do not match"):
        UpsertGoldenCases(world.uow).execute([case])
    assert world.state.golden == {}


def test_upserting_no_cases_stores_nothing(world: World) -> None:
    assert UpsertGoldenCases(world.uow).execute([]) == 0
    assert world.state.golden == {}
