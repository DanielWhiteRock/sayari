"""Prompts, rulesets and ladders share one lifecycle: draft, active, retired; one active each."""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text

from docpipe.domain.config_models import NewTier, RulerPattern, RulesetChanges
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind
from docpipe.infrastructure.db.uow import SqlTransaction, SqlUnitOfWork

DRAFT, ACTIVE, RETIRED = ConfigStatus.DRAFT, ConfigStatus.ACTIVE, ConfigStatus.RETIRED
ACTIVE_VERSIONS = {
    "prompt": "select count(*) from prompts where status = 'active' and name = 'classify_v1'",
    "ruleset": (
        "select count(distinct ruleset_version) from entity_ruler_patterns where status = 'active'"
    ),
    "ladder": "select count(distinct ladder_version) from escalation_tiers where status = 'active'",
}


def two_tiers(tx: SqlTransaction) -> list[NewTier]:
    prompt_id = tx.config.active_prompt("classify_v1").id
    return [
        NewTier(level=0, model=None, prompt_id=None, context_scope=ContextScope.NONE,
                accept_threshold=1.0, batch_size=50),
        NewTier(level=1, model="claude-haiku-5-5", prompt_id=prompt_id,
                context_scope=ContextScope.PARAGRAPH, accept_threshold=0.9, batch_size=5),
    ]  # fmt: skip


def widget() -> RulerPattern:
    return RulerPattern(label="PRODUCT", pattern="Widget Pro", confidence=NlpConfidence.HIGH)


@dataclass(frozen=True)
class Kind:
    """One kind of versioned configuration, addressed by a reference (prompt id or version)."""

    name: str
    draft: Callable[[SqlTransaction], object]
    activate: Callable[[SqlTransaction, object], None]
    active: Callable[[SqlTransaction], object]
    status: Callable[[SqlTransaction, object], ConfigStatus]
    missing: object

    def __str__(self) -> str:
        return self.name


KINDS = [
    Kind(
        name="prompt",
        draft=lambda tx: (
            tx.config.create_prompt_draft(
                "classify_v1", PromptKind.CLASSIFICATION, "New wording.", "ana"
            ).id
        ),
        activate=lambda tx, ref: tx.config.activate_prompt(ref),  # type: ignore[arg-type]
        active=lambda tx: tx.config.active_prompt("classify_v1").id,
        status=lambda tx, ref: tx.config.prompt(ref).status,  # type: ignore[arg-type]
        missing=uuid4(),
    ),
    Kind(
        name="ruleset",
        draft=lambda tx: (
            tx.config.create_ruleset_draft(RulesetChanges(add=[widget()]), "ana").version
        ),
        activate=lambda tx, ref: tx.config.activate_ruleset(ref),  # type: ignore[arg-type]
        active=lambda tx: tx.config.active_ruleset().version,
        status=lambda tx, ref: tx.config.ruleset_status(ref),  # type: ignore[arg-type]
        missing=99,
    ),
    Kind(
        name="ladder",
        draft=lambda tx: tx.config.create_ladder_draft(two_tiers(tx), "ana").version,
        activate=lambda tx, ref: tx.config.activate_ladder(ref),  # type: ignore[arg-type]
        active=lambda tx: tx.config.active_ladder().version,
        status=lambda tx, ref: tx.config.ladder_status(ref),  # type: ignore[arg-type]
        missing=99,
    ),
]
every_kind = pytest.mark.parametrize("kind", KINDS, ids=str)


def active_versions(engine: Engine, kind: Kind) -> int:
    """How many versions of a kind are active, as committed."""
    with engine.connect() as connection:
        return int(connection.execute(text(ACTIVE_VERSIONS[kind.name])).scalar_one())


@every_kind
def test_a_draft_is_stored_as_a_draft_and_leaves_the_active_version_in_place(
    seeded: SqlUnitOfWork, kind: Kind
) -> None:
    with seeded.begin() as tx:
        before = kind.active(tx)
        draft = kind.draft(tx)
    with seeded.begin() as tx:
        assert kind.status(tx, draft) is DRAFT
        assert kind.active(tx) == before != draft
        assert kind.status(tx, before) is ACTIVE


@every_kind
def test_activating_a_draft_retires_the_version_it_replaces(
    seeded: SqlUnitOfWork, clean_db: Engine, kind: Kind
) -> None:
    with seeded.begin() as tx:
        before = kind.active(tx)
        draft = kind.draft(tx)
        kind.activate(tx, draft)
    with seeded.begin() as tx:
        assert kind.active(tx) == draft
        assert (kind.status(tx, draft), kind.status(tx, before)) == (ACTIVE, RETIRED)
    assert active_versions(clean_db, kind) == 1


@every_kind
def test_a_retired_version_can_be_brought_back_which_retires_its_successor(
    seeded: SqlUnitOfWork, clean_db: Engine, kind: Kind
) -> None:
    with seeded.begin() as tx:
        original = kind.active(tx)
        successor = kind.draft(tx)
        kind.activate(tx, successor)
    with seeded.begin() as tx:
        kind.activate(tx, original)
    with seeded.begin() as tx:
        assert kind.active(tx) == original
        assert (kind.status(tx, original), kind.status(tx, successor)) == (ACTIVE, RETIRED)
    assert active_versions(clean_db, kind) == 1


@every_kind
def test_activating_the_version_that_is_already_active_changes_nothing(
    seeded: SqlUnitOfWork, clean_db: Engine, kind: Kind
) -> None:
    with seeded.begin() as tx:
        current = kind.active(tx)
        kind.activate(tx, current)
    with seeded.begin() as tx:
        assert kind.active(tx) == current and kind.status(tx, current) is ACTIVE
    assert active_versions(clean_db, kind) == 1


@every_kind
def test_only_one_version_is_active_after_any_sequence_of_activations(
    seeded: SqlUnitOfWork, clean_db: Engine, kind: Kind
) -> None:
    with seeded.begin() as tx:
        refs = [kind.active(tx), kind.draft(tx), kind.draft(tx), kind.draft(tx)]
    for index in (2, 1, 3, 0, 2):
        with seeded.begin() as tx:
            kind.activate(tx, refs[index])
        assert active_versions(clean_db, kind) == 1
    with seeded.begin() as tx:
        statuses = [kind.status(tx, ref) for ref in refs]
    assert statuses == [RETIRED, RETIRED, ACTIVE, RETIRED]


@every_kind
def test_an_activation_that_fails_before_commit_leaves_the_old_version_active(
    seeded: SqlUnitOfWork, kind: Kind
) -> None:
    with seeded.begin() as tx:
        before = kind.active(tx)
        draft = kind.draft(tx)
    with pytest.raises(RuntimeError), seeded.begin() as tx:
        kind.activate(tx, draft)
        assert kind.active(tx) == draft
        raise RuntimeError("evaluation gate failed after activation")
    with seeded.begin() as tx:
        assert kind.active(tx) == before
        assert (kind.status(tx, before), kind.status(tx, draft)) == (ACTIVE, DRAFT)


@every_kind
def test_other_connections_keep_seeing_the_old_version_until_the_activation_commits(
    seeded: SqlUnitOfWork, kind: Kind
) -> None:
    with seeded.begin() as tx:
        before = kind.active(tx)
        draft = kind.draft(tx)
    with seeded.begin() as activating:
        kind.activate(activating, draft)
        with seeded.begin() as reader:
            assert kind.active(reader) == before, "never a moment with no active version"
            assert kind.status(reader, draft) is DRAFT
    with seeded.begin() as reader:
        assert kind.active(reader) == draft


@every_kind
def test_activating_a_version_that_does_not_exist_raises_and_retires_nothing(
    seeded: SqlUnitOfWork, clean_db: Engine, kind: Kind
) -> None:
    with seeded.begin() as tx:
        before = kind.active(tx)
    with pytest.raises(LookupError, match="does not exist"), seeded.begin() as tx:
        kind.activate(tx, kind.missing)
    with seeded.begin() as tx:
        assert kind.active(tx) == before
    assert active_versions(clean_db, kind) == 1


@every_kind
def test_the_status_of_a_version_that_does_not_exist_is_a_lookup_error(
    seeded: SqlUnitOfWork, kind: Kind
) -> None:
    with seeded.begin() as tx, pytest.raises(LookupError):
        kind.status(tx, kind.missing)


@every_kind
def test_a_draft_created_in_a_failed_transaction_is_not_kept(
    seeded: SqlUnitOfWork, kind: Kind
) -> None:
    with pytest.raises(RuntimeError), seeded.begin() as tx:
        lost = kind.draft(tx)
        raise RuntimeError("request failed")
    with seeded.begin() as tx:
        with pytest.raises(LookupError):
            kind.status(tx, lost)
        kept = kind.draft(tx)
        assert kind.status(tx, kept) is DRAFT


def test_drafts_are_numbered_after_the_newest_version_even_if_that_is_an_unused_draft(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        config = tx.config
        prompts = [
            config.create_prompt_draft("classify_v1", PromptKind.CLASSIFICATION, text, "ana")
            for text in ("A", "B")
        ]
        rulesets = [config.create_ruleset_draft(RulesetChanges(), "ana") for _ in range(2)]
        ladders = [config.create_ladder_draft(two_tiers(tx), "ana") for _ in range(2)]
    assert [item.version for item in prompts] == [2, 3]
    assert [item.version for item in rulesets] == [2, 3]
    assert [item.version for item in ladders] == [2, 3]


def test_prompt_versions_are_numbered_per_name(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        judge = tx.config.create_prompt_draft("judge_v1", PromptKind.JUDGE, "J2", "ana")
        classify = tx.config.create_prompt_draft(
            "classify_v1", PromptKind.CLASSIFICATION, "C2", "a"
        )
        fresh = tx.config.create_prompt_draft("triage", PromptKind.CLASSIFICATION, "T1", "ana")
    assert (judge.version, classify.version, fresh.version) == (2, 2, 1)


def test_activating_a_prompt_does_not_touch_prompts_of_another_name(
    seeded: SqlUnitOfWork,
) -> None:
    with seeded.begin() as tx:
        judge = tx.config.active_prompt("judge_v1")
        draft = tx.config.create_prompt_draft("classify_v1", PromptKind.CLASSIFICATION, "N", "a")
        tx.config.activate_prompt(draft.id)
    with seeded.begin() as tx:
        assert tx.config.active_prompt("judge_v1") == judge
        assert tx.config.active_prompt("classify_v1").version == 2


def test_the_first_version_of_a_new_prompt_name_can_be_activated(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        draft = tx.config.create_prompt_draft("triage", PromptKind.CLASSIFICATION, "T", "ana")
        with pytest.raises(LookupError, match="no active prompt named 'triage'"):
            tx.config.active_prompt("triage")
        tx.config.activate_prompt(draft.id)
        assert tx.config.active_prompt("triage").id == draft.id


def test_a_prompt_is_read_back_by_id_and_by_name_and_version_with_its_template(
    seeded: SqlUnitOfWork,
) -> None:
    template = 'Classify {tokens}.\n\nRules:\n- "quotes" and unicode: é, 北京'
    with seeded.begin() as tx:
        draft = tx.config.create_prompt_draft("judge_v1", PromptKind.JUDGE, template, "ana")
    with seeded.begin() as tx:
        by_version = tx.config.prompt_by_version("judge_v1", 2)
        assert tx.config.prompt(draft.id) == by_version == draft
        assert (by_version.template, by_version.kind) == (template, PromptKind.JUDGE)
        assert tx.config.prompt_by_version("judge_v1", 1).status is ACTIVE
        with pytest.raises(LookupError, match="has no version 7"):
            tx.config.prompt_by_version("judge_v1", 7)
        with pytest.raises(LookupError):
            tx.config.prompt_by_version("nobody", 1)


def test_who_created_a_draft_is_recorded(seeded: SqlUnitOfWork, clean_db: Engine) -> None:
    with seeded.begin() as tx:
        tx.config.create_prompt_draft("classify_v1", PromptKind.CLASSIFICATION, "N", "ana")
        tx.config.create_ruleset_draft(RulesetChanges(add=[widget()]), "ben")
    with clean_db.connect() as connection:
        prompt_author = connection.execute(
            text("select created_by from prompts where name = 'classify_v1' and version = 2")
        ).scalar_one()
        pattern_authors = connection.execute(
            text("select distinct created_by from entity_ruler_patterns where ruleset_version = 2")
        ).scalars()
        assert (prompt_author, list(pattern_authors)) == ("ana", ["ben"])
