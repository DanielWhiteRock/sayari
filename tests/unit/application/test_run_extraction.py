"""The extraction stage through its use case: tokens, checkpoints, leases and giving up."""

from collections.abc import Callable
from uuid import uuid4

import pytest

from docpipe.application.extraction import RunExtraction
from docpipe.application.splitting import BoundarySplitter
from docpipe.domain.config_models import Ruleset, RulesetChanges
from docpipe.domain.entities import DocumentPart, ExtractedEntity
from docpipe.domain.enums import JobStatus, RunStatus, Stage, TokenStatus
from docpipe.domain.ports import Extractor
from tests.unit.application.conftest import (
    HIGH,
    LEASE,
    LOW,
    MAX_ATTEMPTS,
    REVIEW,
    PhraseExtractor,
    World,
)

TEXT = "John Smith works at Acme Corp. He likes the thing."
PHRASES = {"John Smith": ("PERSON", LOW), "Acme Corp": ("ORG", HIGH), "thing": ("MISC", REVIEW)}
THREE_PARTS = "Alice came. Bob left. Carol stayed."
NAMES = {name: ("PERSON", LOW) for name in ("Alice", "Bob", "Carol")}


class Boom(RuntimeError):
    pass


class Interfering(PhraseExtractor):
    """Finds the names, but something happens just before one part (or every part) is extracted."""

    def __init__(self, before_part: int | None, event: Callable[[], object]) -> None:
        super().__init__(NAMES)
        self._before_part = before_part
        self._event = event

    def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
        if self._before_part in (None, len(self.parts)):
            self._event()
        return super().extract(part)


def crash() -> None:
    raise Boom


def run_extraction(world: World, extractor: Extractor, owner: str = "w1", chars: int = 13) -> None:
    world.extraction(extractor, max_chars=chars).execute(world.job(Stage.EXTRACTION).id, owner)


def test_extracted_tokens_are_stored_pending_on_the_tier_their_band_starts_at(
    world: World,
) -> None:
    world.submit(TEXT)
    run_extraction(world, PhraseExtractor(PHRASES), chars=1000)
    tokens = world.tokens()
    assert [(t.text, t.nlp_entity_type, t.tier) for t in tokens] == [
        ("John Smith", "PERSON", 1),
        ("Acme Corp", "ORG", 0),
        ("thing", "MISC", 2),
    ]
    assert {t.status for t in tokens} == {TokenStatus.PENDING}
    assert all(TEXT[t.char_start : t.char_end] == t.text for t in tokens)
    assert all(t.classification is None and t.classified_at is None for t in tokens)


def test_finishing_fixes_the_total_and_hands_the_run_to_classification(world: World) -> None:
    world.submit(TEXT)
    world.clock.advance(7)
    run_extraction(world, PhraseExtractor(PHRASES), chars=1000)
    run = world.run()
    assert (run.status, run.total_tokens, run.processed_count) == (RunStatus.CLASSIFYING, 3, 0)
    done, queued = world.job(Stage.EXTRACTION), world.job(Stage.CLASSIFICATION)
    assert (done.status, done.attempts, done.lease_owner) == (JobStatus.SUCCEEDED, 1, None)
    assert done.started_at == done.ended_at == world.clock.now()
    assert (queued.status, queued.attempts, queued.created_at) == (
        JobStatus.PENDING,
        0,
        world.clock.now(),
    )


def test_a_document_without_entities_still_moves_on_with_a_total_of_zero(world: World) -> None:
    world.submit("no names in this one.")
    run_extraction(world, PhraseExtractor(PHRASES))
    assert (world.run().status, world.run().total_tokens) == (RunStatus.CLASSIFYING, 0)
    assert world.job(Stage.CLASSIFICATION).status is JobStatus.PENDING


def test_an_empty_document_has_no_parts_and_finishes_at_once(world: World) -> None:
    world.submit("")
    extractor = PhraseExtractor(PHRASES)
    run_extraction(world, extractor)
    assert extractor.parts == [] and world.run().total_tokens == 0
    assert world.job(Stage.EXTRACTION).status is JobStatus.SUCCEEDED


def test_every_part_is_extracted_once_and_the_checkpoint_ends_at_the_text_length(
    world: World,
) -> None:
    world.submit(THREE_PARTS)
    extractor = PhraseExtractor(NAMES)
    run_extraction(world, extractor)
    assert [part.text for part in extractor.parts] == [
        "Alice came. ",
        "Bob left. ",
        "Carol stayed.",
    ]
    assert world.job(Stage.EXTRACTION).checkpoint == len(THREE_PARTS)
    assert [token.text for token in world.tokens()] == ["Alice", "Bob", "Carol"]


def test_the_run_is_marked_extracting_while_parts_are_being_processed(world: World) -> None:
    world.submit(THREE_PARTS)
    seen: list[tuple[RunStatus, JobStatus]] = []
    extractor = Interfering(
        1, lambda: seen.append((world.run().status, world.job(Stage.EXTRACTION).status))
    )
    run_extraction(world, extractor)
    assert seen == [(RunStatus.EXTRACTING, JobStatus.RUNNING)]


def test_a_crash_keeps_the_parts_already_committed_and_their_checkpoint(world: World) -> None:
    world.submit(THREE_PARTS)
    with pytest.raises(Boom):
        run_extraction(world, Interfering(2, crash))
    job = world.job(Stage.EXTRACTION)
    assert (job.status, job.checkpoint) == (JobStatus.RUNNING, len("Alice came. Bob left. "))
    assert [token.text for token in world.tokens()] == ["Alice", "Bob"]
    assert world.run().total_tokens is None and world.run().status is RunStatus.EXTRACTING


def test_a_second_worker_resumes_after_the_checkpoint_once_the_lease_has_run_out(
    world: World,
) -> None:
    world.submit(THREE_PARTS)
    with pytest.raises(Boom):
        run_extraction(world, Interfering(2, crash), owner="w1")
    world.clock.advance(LEASE + 1)
    second = PhraseExtractor(NAMES)
    run_extraction(world, second, owner="w2")
    assert [part.text for part in second.parts] == ["Carol stayed."]
    assert second.parts[0].base_offset == len("Alice came. Bob left. ")
    assert [token.text for token in world.tokens()] == ["Alice", "Bob", "Carol"]
    job = world.job(Stage.EXTRACTION)
    assert (job.status, job.attempts, world.run().total_tokens) == (JobStatus.SUCCEEDED, 2, 3)


def test_a_resumed_job_keeps_the_time_it_first_started(world: World) -> None:
    world.submit(THREE_PARTS)
    first_start = world.clock.now()
    with pytest.raises(Boom):
        run_extraction(world, Interfering(1, crash))
    world.clock.advance(LEASE + 1)
    run_extraction(world, PhraseExtractor(NAMES), owner="w2")
    job = world.job(Stage.EXTRACTION)
    assert job.started_at == first_start and job.ended_at == world.clock.now()


def test_a_job_under_a_live_lease_is_not_touched_by_another_worker(world: World) -> None:
    world.submit(THREE_PARTS)
    with pytest.raises(Boom):
        run_extraction(world, Interfering(1, crash), owner="w1")
    world.clock.advance(LEASE)  # the lease expires strictly after its last second
    intruder = PhraseExtractor(NAMES)
    run_extraction(world, intruder, owner="w2")
    job = world.job(Stage.EXTRACTION)
    assert intruder.parts == [] and (job.lease_owner, job.attempts) == ("w1", 1)


def test_each_committed_part_extends_the_lease_so_a_long_document_is_not_lost(
    world: World,
) -> None:
    world.submit(THREE_PARTS)
    slow = Interfering(None, lambda: world.clock.advance(LEASE - 1))
    run_extraction(world, slow)
    assert world.job(Stage.EXTRACTION).status is JobStatus.SUCCEEDED
    assert world.run().total_tokens == 3


def test_a_worker_that_outlives_its_lease_stops_without_writing_the_late_part(
    world: World,
) -> None:
    world.submit(THREE_PARTS)
    run_extraction(world, Interfering(1, lambda: world.clock.advance(LEASE + 1)))
    job = world.job(Stage.EXTRACTION)
    assert [token.text for token in world.tokens()] == ["Alice"]
    assert (job.status, job.checkpoint) == (JobStatus.RUNNING, len("Alice came. "))
    assert world.run().status is RunStatus.EXTRACTING and world.run().total_tokens is None
    assert [j.stage for j in world.state.jobs.values()] == [Stage.EXTRACTION]


def test_a_run_superseded_mid_extraction_gets_no_more_tokens_and_no_classification_job(
    world: World,
) -> None:
    old_run = world.submit(THREE_PARTS).run
    old_job = world.job(Stage.EXTRACTION)
    extractor = Interfering(1, lambda: world.submit("Entirely new text."))
    world.extraction(extractor, max_chars=13).execute(old_job.id, "w1")
    assert world.state.tokens == {}
    assert world.state.runs[old_run.id].status is RunStatus.SUPERSEDED
    assert world.state.jobs[old_job.id].status is JobStatus.CANCELLED
    stages = [j.stage for j in world.state.jobs.values() if j.run_id == old_run.id]
    assert stages == [Stage.EXTRACTION]
    assert world.run().status is RunStatus.PENDING, "the new run is untouched"


def test_after_the_allowed_attempts_the_job_and_its_run_fail_with_the_reason(
    world: World,
) -> None:
    world.submit(THREE_PARTS)
    for _ in range(MAX_ATTEMPTS):
        with pytest.raises(Boom):
            run_extraction(world, Interfering(0, crash))
        world.clock.advance(LEASE + 1)
    never_called = PhraseExtractor(NAMES)
    run_extraction(world, never_called)
    job, run = world.job(Stage.EXTRACTION), world.run()
    assert never_called.parts == []
    assert (job.status, job.last_error) == (JobStatus.FAILED, "gave up after 3 attempts")
    assert (job.attempts, job.lease_owner, job.ended_at) == (4, None, world.clock.now())
    assert (run.status, run.completed_at) == (RunStatus.FAILED, world.clock.now())


def test_the_last_allowed_attempt_still_runs(world: World) -> None:
    world.submit(THREE_PARTS)
    for _ in range(MAX_ATTEMPTS - 1):
        with pytest.raises(Boom):
            run_extraction(world, Interfering(0, crash))
        world.clock.advance(LEASE + 1)
    run_extraction(world, PhraseExtractor(NAMES))
    job = world.job(Stage.EXTRACTION)
    assert (job.status, job.attempts) == (JobStatus.SUCCEEDED, MAX_ATTEMPTS)


def test_running_a_finished_job_again_changes_nothing(world: World) -> None:
    world.submit(THREE_PARTS)
    run_extraction(world, PhraseExtractor(NAMES))
    before = (dict(world.state.jobs), dict(world.state.tokens), dict(world.state.runs))
    again = PhraseExtractor(NAMES)
    run_extraction(world, again)
    assert again.parts == []
    assert (world.state.jobs, world.state.tokens, world.state.runs) == before


def test_an_unknown_job_id_is_ignored(world: World) -> None:
    extractor = PhraseExtractor(NAMES)
    world.extraction(extractor).execute(uuid4(), "w1")
    assert extractor.parts == [] and world.state.jobs == {}


def test_the_extractor_is_built_from_the_ruleset_the_run_was_submitted_with(
    world: World,
) -> None:
    world.submit(TEXT)
    with world.uow.begin() as tx:
        draft = tx.config.create_ruleset_draft(RulesetChanges(), "test")
        tx.config.activate_ruleset(draft.version)
    built_from: list[Ruleset] = []

    def extractor_for(ruleset: Ruleset) -> Extractor:
        built_from.append(ruleset)
        return PhraseExtractor(PHRASES)

    RunExtraction(
        world.uow, BoundarySplitter(1000), extractor_for, world.clock, LEASE, MAX_ATTEMPTS
    ).execute(world.job(Stage.EXTRACTION).id, "w1")
    assert [ruleset.version for ruleset in built_from] == [1]
    assert [item.pattern for item in built_from[0].patterns] == ["Acme Corp"]
