"""What a ruleset, a ladder and the golden set contain once stored, and how drafts are built."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from docpipe.domain.config_models import GoldenCase, NewTier, RulerPattern, RulesetChanges
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage
from docpipe.infrastructure.db.uow import SqlTransaction, SqlUnitOfWork
from tests.support.db_extra import count_rows

TOKEN_PATTERN: list[dict[str, object]] = [
    {"LOWER": {"IN": ["gmbh", "s.a."]}},
    {"IS_TITLE": True, "OP": "+"},
    {"TEXT": "Zoë"},
]


def pattern(phrase: str | list[dict[str, object]], label: str = "PRODUCT") -> RulerPattern:
    return RulerPattern(label=label, pattern=phrase, confidence=NlpConfidence.HIGH)


def shape(item: RulerPattern) -> tuple[str, str, str]:
    """A pattern without its id, comparable across ruleset versions."""
    return item.label, str(item.pattern), item.confidence.value


def tier(level: int, prompt_id: UUID | None = None, **overrides: object) -> NewTier:
    values: dict[str, object] = {
        "level": level,
        "model": None if level == 0 else f"model-{level}",
        "prompt_id": prompt_id,
        "context_scope": ContextScope.NONE if level == 0 else ContextScope.SENTENCE,
        "accept_threshold": 1.0 if level == 0 else 0.8,
        "batch_size": 10,
    }
    return NewTier.model_validate({**values, **overrides})


def classify_prompt(tx: SqlTransaction) -> UUID:
    return tx.config.active_prompt("classify_v1").id


def golden(text_: str, stage: Stage = Stage.EXTRACTION, **overrides: object) -> GoldenCase:
    values: dict[str, object] = {
        "dataset": "mine",
        "target_stage": stage,
        "text": text_,
        "expected": {"entities": []},
    }
    return GoldenCase.model_validate({**values, **overrides})


def test_string_and_token_patterns_are_read_back_as_they_were_drafted(
    seeded: SqlUnitOfWork,
) -> None:
    added = [
        pattern("Widget Pro"),
        RulerPattern(label="GADGET", pattern=TOKEN_PATTERN, confidence=NlpConfidence.REVIEW),
    ]
    with seeded.begin() as tx:
        version = tx.config.create_ruleset_draft(RulesetChanges(add=added), "ana").version
    with seeded.begin() as tx:
        stored = {item.label: item for item in tx.config.ruleset(version).patterns}
    assert stored["PRODUCT"].pattern == "Widget Pro"
    assert stored["PRODUCT"].confidence is NlpConfidence.HIGH
    assert stored["GADGET"].pattern == TOKEN_PATTERN
    assert stored["GADGET"].confidence is NlpConfidence.REVIEW


def test_a_ruleset_draft_starts_from_the_active_ruleset_not_from_an_earlier_draft(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        active = tx.config.active_ruleset()
        tx.config.create_ruleset_draft(RulesetChanges(add=[pattern("Abandoned Idea")]), "ana")
        second = tx.config.create_ruleset_draft(RulesetChanges(add=[pattern("Widget Pro")]), "ana")
    phrases = [item.pattern for item in second.patterns]
    assert "Abandoned Idea" not in phrases and "Widget Pro" in phrases
    assert len(second.patterns) == len(active.patterns) + 1


def test_a_draft_built_after_an_activation_starts_from_the_newly_active_ruleset(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        first = tx.config.create_ruleset_draft(RulesetChanges(add=[pattern("Widget Pro")]), "ana")
        tx.config.activate_ruleset(first.version)
        second = tx.config.create_ruleset_draft(RulesetChanges(add=[pattern("Gadget")]), "ana")
    phrases = [item.pattern for item in second.patterns]
    assert phrases.count("Widget Pro") == 1 and phrases.count("Gadget") == 1
    assert second.version == first.version + 1


def test_removing_patterns_leaves_the_active_ruleset_itself_intact(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        active = tx.config.active_ruleset()
        doomed = [item.id for item in active.patterns[:3] if item.id is not None]
        draft = tx.config.create_ruleset_draft(RulesetChanges(remove_ids=doomed), "ana")
    with seeded.begin() as tx:
        assert tx.config.active_ruleset() == active
    assert len(draft.patterns) == len(active.patterns) - 3
    kept = sorted(shape(item) for item in active.patterns[3:])
    assert sorted(shape(item) for item in draft.patterns) == kept


def test_asking_to_remove_a_pattern_that_is_not_in_the_active_ruleset_removes_nothing(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        active = tx.config.active_ruleset()
        draft = tx.config.create_ruleset_draft(RulesetChanges(remove_ids=[uuid4()]), "ana")
    assert len(draft.patterns) == len(active.patterns)


def test_a_ruleset_draft_needs_an_active_ruleset_to_start_from(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx, pytest.raises(LookupError, match="no active ruleset"):
        tx.config.create_ruleset_draft(RulesetChanges(add=[pattern("Widget Pro")]), "ana")


def test_a_ruleset_version_nobody_stored_reads_as_empty(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        assert tx.config.ruleset(42).patterns == []


def test_a_ladder_is_read_back_lowest_level_first_however_its_tiers_were_given(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        prompt_id = classify_prompt(tx)
        shuffled = [tier(2, prompt_id), tier(0), tier(3, prompt_id), tier(1, prompt_id)]
        version = tx.config.create_ladder_draft(shuffled, "ana").version
    with seeded.begin() as tx:
        ladder = tx.config.ladder(version)
    assert [item.level for item in ladder.tiers] == [0, 1, 2, 3]
    assert (ladder.top_level, ladder.tier(2)) == (3, ladder.tiers[2])


def test_every_setting_of_a_tier_is_stored(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        prompt_id = classify_prompt(tx)
        custom = tier(1, prompt_id, model="claude-opus-5-5", context_scope=ContextScope.SECTION,
                      accept_threshold=0.65, batch_size=3)  # fmt: skip
        version = tx.config.create_ladder_draft([tier(0), custom], "ana").version
    with seeded.begin() as tx:
        rules, llm = tx.config.ladder(version).tiers
    assert (rules.model, rules.prompt_id, rules.context_scope) == (None, None, ContextScope.NONE)
    assert (llm.model, llm.prompt_id) == ("claude-opus-5-5", prompt_id)
    assert (llm.context_scope, llm.accept_threshold, llm.batch_size) == (
        ContextScope.SECTION,
        0.65,
        3,
    )


@pytest.mark.parametrize("levels", [[1, 2], [0, 2], [0, 1, 1], [0, 1, 3]])
def test_a_ladder_whose_levels_do_not_run_from_zero_without_gaps_is_not_stored(
    seeded: SqlUnitOfWork, clean_db: Engine, levels: list[int]
) -> None:
    before = count_rows(clean_db, "escalation_tiers")
    with pytest.raises((ValueError, IntegrityError)), seeded.begin() as tx:
        prompt_id = classify_prompt(tx)
        tiers = [tier(level, None if level == 0 else prompt_id) for level in levels]
        tx.config.create_ladder_draft(tiers, "ana")
    assert count_rows(clean_db, "escalation_tiers") == before


def test_a_ladder_naming_a_prompt_that_does_not_exist_is_not_stored(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    before = count_rows(clean_db, "escalation_tiers")
    with pytest.raises(IntegrityError), seeded.begin() as tx:
        tx.config.create_ladder_draft([tier(0), tier(1, uuid4())], "ana")
    assert count_rows(clean_db, "escalation_tiers") == before


def test_reading_a_ladder_version_that_does_not_exist_is_a_lookup_error(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx, pytest.raises(LookupError, match="ladder version 9"):
        tx.config.ladder(9)


def test_a_ladder_keeps_pointing_at_the_prompt_version_it_was_built_with(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        pinned = classify_prompt(tx)
        newer = tx.config.create_prompt_draft(
            "classify_v1", PromptKind.CLASSIFICATION, "New.", "ana"
        )
        tx.config.activate_prompt(newer.id)
    with seeded.begin() as tx:
        used = {item.prompt_id for item in tx.config.active_ladder().tiers if item.prompt_id}
        assert used == {pinned}
        assert tx.config.prompt(pinned).status is ConfigStatus.RETIRED


def test_golden_cases_keep_the_id_they_were_given_and_who_added_them(
    uow: SqlUnitOfWork, clean_db: Engine
) -> None:
    case_id = uuid4()
    with uow.begin() as tx:
        tx.config.upsert_golden_cases([golden("Acme hired Ann.", id=case_id)], created_by="ana")
        (stored,) = tx.config.golden_cases("mine", Stage.EXTRACTION)
    assert stored.id == case_id
    assert count_rows(clean_db, "golden_set", "created_by = 'ana'") == 1


def test_changing_the_text_of_a_golden_case_with_an_id_edits_it_in_place(
    uow: SqlUnitOfWork,
) -> None:
    case_id = uuid4()
    with uow.begin() as tx:
        tx.config.upsert_golden_cases([golden("Acme hired Ann.", id=case_id)])
        tx.config.upsert_golden_cases([golden("Acme hired Anne.", id=case_id, expected={"n": 2})])
        (stored,) = tx.config.golden_cases("mine", Stage.EXTRACTION)
    assert (stored.id, stored.text, stored.expected) == (case_id, "Acme hired Anne.", {"n": 2})


def test_cases_without_an_id_are_told_apart_by_dataset_stage_and_text(
    uow: SqlUnitOfWork,
) -> None:
    classification = {"token": "Acme", "nlp_entity_type": "ORG", "classification": "COMPANY"}
    cases = [
        golden("Acme hired Ann."),
        golden("Acme hired Ann.", dataset="other"),
        golden("Acme hired Ann.", Stage.CLASSIFICATION, expected=classification),
        golden("Acme hired Bob."),
    ]
    with uow.begin() as tx:
        assert tx.config.upsert_golden_cases(cases) == 4
        assert tx.config.upsert_golden_cases(cases) == 4
        assert len(tx.config.golden_cases("mine", Stage.EXTRACTION)) == 2
        assert len(tx.config.golden_cases("other", Stage.EXTRACTION)) == 1
        assert len(tx.config.golden_cases("mine", Stage.CLASSIFICATION)) == 1
        assert tx.config.golden_cases("other", Stage.CLASSIFICATION) == []


def test_re_adding_a_case_keeps_its_id_stable(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        tx.config.upsert_golden_cases([golden("Acme hired Ann.")])
        first = tx.config.golden_cases("mine", Stage.EXTRACTION)[0].id
    with uow.begin() as tx:
        tx.config.upsert_golden_cases([golden("Acme hired Ann.", expected={"entities": [1]})])
        (again,) = tx.config.golden_cases("mine", Stage.EXTRACTION)
    assert again.id == first and again.expected == {"entities": [1]}


def test_golden_cases_added_in_a_failed_transaction_are_all_dropped(
    uow: SqlUnitOfWork, clean_db: Engine
) -> None:
    with pytest.raises(IntegrityError), uow.begin() as tx:
        tx.config.upsert_golden_cases([golden("One."), golden("Two.")])
        tx.connection.execute(
            text("insert into golden_set (dataset, target_stage, text, expected, created_by) "
                 "values ('mine', 'bogus', 'x', '{}', 'ana')")
        )  # fmt: skip
    assert count_rows(clean_db, "golden_set") == 0


def test_adding_no_golden_cases_reports_zero(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        assert tx.config.upsert_golden_cases([]) == 0
