"""Configuration versions: drafts, activation and lookups."""

from uuid import uuid4

import pytest
from sqlalchemy import text

from docpipe.domain.config_models import GoldenCase, NewTier, RulerPattern, RulesetChanges
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage
from docpipe.infrastructure.db.uow import SqlUnitOfWork


def pattern(label: str = "PRODUCT", phrase: str = "Widget Pro") -> RulerPattern:
    return RulerPattern(label=label, pattern=phrase, confidence=NlpConfidence.HIGH)


def test_no_active_ruleset_raises_lookup_error(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx, pytest.raises(LookupError):
        tx.config.active_ruleset()


def test_no_active_ladder_raises_lookup_error(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx, pytest.raises(LookupError):
        tx.config.active_ladder()


def test_unknown_prompt_raises_lookup_error(uow: SqlUnitOfWork) -> None:
    with uow.begin() as tx:
        with pytest.raises(LookupError):
            tx.config.active_prompt("nope")
        with pytest.raises(LookupError):
            tx.config.prompt(uuid4())


def test_prompt_draft_gets_next_version_and_is_not_active(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        draft = tx.config.create_prompt_draft(
            "classify_v1", PromptKind.CLASSIFICATION, "New text.", "ana"
        )
        assert draft.version == 2 and draft.status is ConfigStatus.DRAFT
        assert tx.config.active_prompt("classify_v1").version == 1


def test_first_draft_of_a_new_prompt_name_is_version_one(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        draft = tx.config.create_prompt_draft("brand_new", PromptKind.JUDGE, "T", "ana")
        assert draft.version == 1 and tx.config.prompt(draft.id) == draft


def test_activate_prompt_enforces_single_active(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        draft = tx.config.create_prompt_draft("classify_v1", PromptKind.CLASSIFICATION, "N", "a")
        tx.config.activate_prompt(draft.id)
        assert tx.config.active_prompt("classify_v1").id == draft.id
    with seeded.begin() as tx:
        rows = tx.connection.execute(
            text("select version, status from prompts where name = 'classify_v1' order by version")
        ).all()
        assert [(row.version, row.status) for row in rows] == [(1, "retired"), (2, "active")]


def test_ruleset_draft_is_copy_of_active_plus_changes(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        active = tx.config.active_ruleset()
        removed = active.patterns[0]
        assert removed.id is not None
        changes = RulesetChanges(add=[pattern()], remove_ids=[removed.id])
        draft = tx.config.create_ruleset_draft(changes, "ana")
        assert draft.version == active.version + 1
        assert len(draft.patterns) == len(active.patterns)
        assert any(item.pattern == "Widget Pro" for item in draft.patterns)
        kept = {(item.label, str(item.pattern)) for item in draft.patterns}
        assert (removed.label, str(removed.pattern)) not in kept
        assert tx.config.active_ruleset().version == active.version


def test_ruleset_draft_patterns_get_their_own_ids(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        active_ids = {item.id for item in tx.config.active_ruleset().patterns}
        draft = tx.config.create_ruleset_draft(RulesetChanges(), "ana")
        assert active_ids.isdisjoint({item.id for item in draft.patterns})


def test_activate_ruleset_retires_the_previous_one(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        draft = tx.config.create_ruleset_draft(RulesetChanges(add=[pattern()]), "ana")
        tx.config.activate_ruleset(draft.version)
        assert tx.config.active_ruleset().version == draft.version
        statuses = tx.connection.execute(
            text("select distinct ruleset_version, status from entity_ruler_patterns order by 1")
        ).all()
        assert [(row.ruleset_version, row.status) for row in statuses] == [
            (1, "retired"),
            (2, "active"),
        ]


def test_activating_an_unknown_ruleset_raises(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx, pytest.raises(LookupError):
        tx.config.activate_ruleset(99)


def test_old_ruleset_stays_readable_by_version(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        before = tx.config.active_ruleset()
        draft = tx.config.create_ruleset_draft(RulesetChanges(add=[pattern()]), "ana")
        tx.config.activate_ruleset(draft.version)
        assert tx.config.ruleset(before.version) == before


def test_ladder_draft_and_activation(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        prompt_id = tx.config.active_prompt("classify_v1").id
        tiers = [
            NewTier(level=0, model=None, prompt_id=None, context_scope=ContextScope.NONE,
                    accept_threshold=1.0, batch_size=50),
            NewTier(level=1, model="claude-haiku-5-5", prompt_id=prompt_id,
                    context_scope=ContextScope.PARAGRAPH, accept_threshold=0.9, batch_size=5),
        ]  # fmt: skip
        draft = tx.config.create_ladder_draft(tiers, "ana")
        assert draft.version == 2 and draft.top_level == 1
        assert tx.config.active_ladder().version == 1
        tx.config.activate_ladder(2)
        assert tx.config.active_ladder().top_level == 1
        assert tx.config.ladder(1).top_level == 3


def test_ladder_draft_with_gap_in_levels_is_rejected(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        prompt_id = tx.config.active_prompt("classify_v1").id
        tiers = [
            NewTier(level=0, model=None, prompt_id=None, context_scope=ContextScope.NONE,
                    accept_threshold=1.0, batch_size=50),
            NewTier(level=2, model="m", prompt_id=prompt_id,
                    context_scope=ContextScope.SENTENCE, accept_threshold=0.9, batch_size=5),
        ]  # fmt: skip
        with pytest.raises(ValueError):
            tx.config.create_ladder_draft(tiers, "ana")


def test_golden_cases_filter_by_dataset_and_stage(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        extraction = tx.config.golden_cases("default", Stage.EXTRACTION)
        classification = tx.config.golden_cases("default", Stage.CLASSIFICATION)
        assert len(extraction) >= 20 and len(classification) >= 30
        assert all(case.target_stage is Stage.EXTRACTION for case in extraction)
        assert tx.config.golden_cases("other", Stage.EXTRACTION) == []


def test_upserting_a_golden_case_twice_keeps_one_row(uow: SqlUnitOfWork) -> None:
    case = GoldenCase(
        dataset="d", target_stage=Stage.EXTRACTION, text="Acme Corp.", expected={"entities": []}
    )
    with uow.begin() as tx:
        assert tx.config.upsert_golden_cases([case]) == 1
        tx.config.upsert_golden_cases([case])
        assert len(tx.config.golden_cases("d", Stage.EXTRACTION)) == 1


def test_upserting_changes_the_expected_value(uow: SqlUnitOfWork) -> None:
    first = GoldenCase(dataset="d", target_stage=Stage.EXTRACTION, text="T", expected={"n": 1})
    with uow.begin() as tx:
        tx.config.upsert_golden_cases([first])
        tx.config.upsert_golden_cases([first.model_copy(update={"expected": {"n": 2}})])
        assert tx.config.golden_cases("d", Stage.EXTRACTION)[0].expected == {"n": 2}


def test_transaction_rolls_back_on_error(seeded: SqlUnitOfWork) -> None:
    with pytest.raises(RuntimeError), seeded.begin() as tx:
        tx.config.create_prompt_draft("classify_v1", PromptKind.CLASSIFICATION, "N", "a")
        raise RuntimeError("boom")
    with seeded.begin() as tx:
        count = tx.connection.execute(text("select count(*) from prompts where version = 2"))
        assert count.scalar_one() == 0


def test_classification_cases_sharing_a_text_are_separate_rows(uow: SqlUnitOfWork) -> None:
    def case(token: str, label: str) -> GoldenCase:
        expected = {"token": token, "nlp_entity_type": "ORG", "classification": label}
        return GoldenCase(
            dataset="d",
            target_stage=Stage.CLASSIFICATION,
            text="Acme hired Ann.",
            expected=expected,
        )

    with uow.begin() as tx:
        tx.config.upsert_golden_cases([case("Acme", "COMPANY"), case("Ann", "PERSON")])
        tx.config.upsert_golden_cases([case("Ann", "COMPANY")])
        stored = tx.config.golden_cases("d", Stage.CLASSIFICATION)
        labels = {item.expected["token"]: item.expected["classification"] for item in stored}
        assert labels == {"Acme": "COMPANY", "Ann": "COMPANY"}
