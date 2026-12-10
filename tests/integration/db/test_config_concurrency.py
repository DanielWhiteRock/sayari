"""Two administrators editing configuration at the same moment, on two connections."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError, OperationalError

from docpipe.domain.config_models import NewTier, RulerPattern, RulesetChanges
from docpipe.domain.enums import ContextScope, NlpConfidence, PromptKind
from docpipe.infrastructure.db.uow import SqlTransaction, SqlUnitOfWork
from tests.support.db_extra import give_up_on_locks_quickly, submit, wait_until_blocked

Step = Callable[[SqlTransaction], int]


def prompt_draft(tx: SqlTransaction) -> int:
    kind = PromptKind.CLASSIFICATION
    return tx.config.create_prompt_draft("classify_v1", kind, "Wording.", "ana").version


def ruleset_draft(tx: SqlTransaction) -> int:
    added = RulerPattern(label="PRODUCT", pattern="Widget Pro", confidence=NlpConfidence.HIGH)
    return tx.config.create_ruleset_draft(RulesetChanges(add=[added]), "ana").version


def ladder_draft(tx: SqlTransaction) -> int:
    prompt_id = tx.config.active_prompt("classify_v1").id
    tiers = [
        NewTier(level=0, model=None, prompt_id=None, context_scope=ContextScope.NONE,
                accept_threshold=1.0, batch_size=50),
        NewTier(level=1, model="m", prompt_id=prompt_id, context_scope=ContextScope.SENTENCE,
                accept_threshold=0.9, batch_size=5),
    ]  # fmt: skip
    return tx.config.create_ladder_draft(tiers, "ana").version


def active_versions(engine: Engine, table: str, column: str) -> list[int]:
    query = text(f"select distinct {column} from {table} where status = 'active' order by 1")
    with engine.connect() as connection:
        return [int(value) for value in connection.execute(query).scalars()]


def race(uow: SqlUnitOfWork, engine: Engine, first: Step, second: Step) -> Exception | None:
    """Run `first` and hold it open, start `second` until it waits on a lock, then commit `first`.

    Returns what `second` raised, or None if it committed.
    """

    def run_second() -> Exception | None:
        try:
            with uow.begin() as tx:
                second(tx)
        except (IntegrityError, OperationalError, LookupError) as error:
            return error
        return None

    with ThreadPoolExecutor(max_workers=1) as pool:
        with uow.begin() as tx:
            first(tx)
            waiting = pool.submit(run_second)
            wait_until_blocked(engine)
        return waiting.result(timeout=30)


@pytest.mark.parametrize("draft", [prompt_draft, ladder_draft], ids=["prompt", "ladder"])
def test_a_second_draft_cannot_take_a_version_number_another_transaction_is_writing(
    seeded: SqlUnitOfWork, draft: Step
) -> None:
    with seeded.begin() as first:
        assert draft(first) == 2
        with pytest.raises(OperationalError, match="lock timeout"), seeded.begin() as second:
            give_up_on_locks_quickly(second.connection)
            draft(second)
    with seeded.begin() as retry:
        assert draft(retry) == 3


DRAFTS = [prompt_draft, ruleset_draft, ladder_draft]


@pytest.mark.parametrize("draft", DRAFTS, ids=["prompt", "ruleset", "ladder"])
def test_of_two_drafts_racing_for_one_version_number_the_second_waits_and_takes_the_next(
    seeded: SqlUnitOfWork, clean_db: Engine, draft: Step
) -> None:
    lost = race(seeded, clean_db, draft, draft)
    assert lost is None, "the second draft queues behind the first instead of failing"
    with seeded.begin() as tx:
        assert draft(tx) == 4, "versions 2 and 3 were each stored once; the next one is 4"


def test_two_ruleset_drafts_created_at_once_do_not_end_up_as_one_version(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        expected = len(tx.config.active_ruleset().patterns) + 1
    with seeded.begin() as first:
        versions = [ruleset_draft(first)]
        try:
            with seeded.begin() as second:
                give_up_on_locks_quickly(second.connection)
                versions.append(ruleset_draft(second))
        except OperationalError:
            pass  # being refused while the other draft is open would be fine too
    with seeded.begin() as tx:
        assert len(tx.config.ruleset(2).patterns) == expected
    assert len(set(versions)) == len(versions)


def test_two_activations_of_the_same_prompt_name_happen_one_after_the_other(
    seeded: SqlUnitOfWork, clean_db: Engine
) -> None:
    with seeded.begin() as tx:
        kind = PromptKind.CLASSIFICATION
        second_id = tx.config.create_prompt_draft("classify_v1", kind, "Second.", "ana").id
        third_id = tx.config.create_prompt_draft("classify_v1", kind, "Third.", "ben").id

    def activate_second(tx: SqlTransaction) -> int:
        tx.config.activate_prompt(second_id)
        return 2

    def activate_third(tx: SqlTransaction) -> int:
        tx.config.activate_prompt(third_id)
        return 3

    lost = race(seeded, clean_db, activate_second, activate_third)

    assert lost is None, "the second activation queues behind the first"
    with seeded.begin() as tx:
        assert tx.config.active_prompt("classify_v1").id == third_id, "the later one wins"
        assert tx.config.prompt(second_id).status.value != "active"


@pytest.mark.parametrize(
    "draft,table,column",
    [
        (ruleset_draft, "entity_ruler_patterns", "ruleset_version"),
        (ladder_draft, "escalation_tiers", "ladder_version"),
    ],
    ids=["ruleset", "ladder"],
)
def test_two_activations_at_once_leave_exactly_one_version_active(
    seeded: SqlUnitOfWork, clean_db: Engine, draft: Step, table: str, column: str
) -> None:
    with seeded.begin() as tx:
        assert (draft(tx), draft(tx)) == (2, 3)
    activate = "activate_ruleset" if table == "entity_ruler_patterns" else "activate_ladder"

    def activation_of(version: int) -> Step:
        def step(tx: SqlTransaction) -> int:
            getattr(tx.config, activate)(version)
            return version

        return step

    race(seeded, clean_db, activation_of(2), activation_of(3))

    assert len(active_versions(clean_db, table, column)) == 1


def test_a_reader_is_never_blocked_by_an_activation_in_progress(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        version = ruleset_draft(tx)
    with seeded.begin() as activating, seeded.begin() as reader:
        activating.config.activate_ruleset(version)
        give_up_on_locks_quickly(reader.connection)
        assert reader.config.active_ruleset().version == 1
        assert reader.config.active_ladder().version == 1
        assert reader.config.active_prompt("classify_v1").version == 1


def test_a_run_submitted_during_an_activation_pins_the_version_that_was_committed(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        version = ruleset_draft(tx)
    with seeded.begin() as activating:
        activating.config.activate_ruleset(version)
        during = submit(seeded, "doc-during")
    after = submit(seeded, "doc-after")
    assert (during.ruleset_version, after.ruleset_version) == (1, version)
