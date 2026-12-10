"""What a client is told about a document, and failing a job that cannot start."""

from datetime import timedelta
from uuid import uuid4

import pytest

from docpipe.application.job_failure import FailJob
from docpipe.application.status import GetStatus, stage_status
from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
)
from docpipe.domain.enums import JobStatus, RunStatus, Stage
from docpipe.domain.errors import DocumentNotFound, LlmAuthError, LlmUnavailable
from tests.support.classification import SpyClassifier
from tests.unit.application.conftest import HIGH, LEASE, LOW, PhraseExtractor, World

TEXT = "John Smith works at Acme Corp."
PHRASES = {"John Smith": ("PERSON", LOW), "Acme Corp": ("ORG", HIGH)}


class Slow(PhraseExtractor):
    """Takes a fixed time per part, by the test clock."""

    def __init__(self, world: World, seconds: float) -> None:
        super().__init__(PHRASES)
        self._world = world
        self._seconds = seconds

    def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
        self._world.clock.advance(self._seconds)
        return super().extract(part)


def test_an_unknown_document_is_reported_as_not_found_by_name(world: World) -> None:
    with pytest.raises(DocumentNotFound, match="'no-such-doc'"):
        GetStatus(world.uow).execute("no-such-doc")


def test_a_document_row_without_a_run_is_not_found_either(world: World) -> None:
    with world.uow.begin() as tx:
        tx.documents.create("half-made", world.clock.now())
    with pytest.raises(DocumentNotFound):
        GetStatus(world.uow).execute("half-made")


def test_a_fresh_submission_shows_a_pending_extraction_and_no_classification(
    world: World,
) -> None:
    run = world.submit(TEXT).run
    status = GetStatus(world.uow).execute("doc-1")
    assert (status.document_id, status.run_id, status.run_number) == ("doc-1", run.id, 1)
    assert (status.status, status.size_bytes) == (RunStatus.PENDING, len(TEXT))
    assert (status.total_tokens, status.processed_count, status.failed_count) == (None, 0, 0)
    assert status.classification is None
    assert status.extraction is not None
    assert (status.extraction.status, status.extraction.attempts) == (JobStatus.PENDING, 0)
    assert (status.extraction.started_at, status.extraction.duration_seconds) == (None, None)


def test_a_stage_in_flight_has_a_start_but_no_duration(world: World) -> None:
    world.submit(TEXT)
    with world.uow.begin() as tx:
        tx.jobs.claim(world.job(Stage.EXTRACTION).id, "w1", world.clock.now(), LEASE)
    extraction = GetStatus(world.uow).execute("doc-1").extraction
    assert extraction is not None
    assert (extraction.status, extraction.started_at) == (JobStatus.RUNNING, world.clock.now())
    assert (extraction.ended_at, extraction.duration_seconds) == (None, None)


def test_a_finished_stage_reports_how_long_it_took(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    slow = Slow(world, seconds=2.5)
    world.extraction(slow).execute(job.id, "w1")
    status = GetStatus(world.uow).execute("doc-1")
    assert status.extraction is not None and status.classification is not None
    assert (status.extraction.status, status.extraction.duration_seconds) == (
        JobStatus.SUCCEEDED,
        2.5,
    )
    assert (status.status, status.total_tokens) == (RunStatus.CLASSIFYING, 2)
    assert status.classification.status is JobStatus.PENDING


def test_a_completed_run_reports_progress_equal_to_its_total(world: World) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier()).execute(job.id, "w1")
    status = GetStatus(world.uow).execute("doc-1")
    assert (status.status, status.processed_count, status.total_tokens, status.failed_count) == (
        RunStatus.COMPLETED,
        2,
        2,
        0,
    )
    assert status.classification is not None
    assert status.classification.duration_seconds == 0.0


def test_failed_tokens_show_in_the_counts_of_a_completed_run(world: World) -> None:
    def unreachable(request: ClassificationRequest) -> ClassificationResponse:
        raise LlmUnavailable("503")

    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier(unreachable)).execute(job.id, "w1")
    status = GetStatus(world.uow).execute("doc-1")
    assert (status.status, status.processed_count, status.failed_count) == (
        RunStatus.COMPLETED,
        2,
        1,
    )


def test_a_failed_stage_tells_the_client_why(world: World) -> None:
    def bad_key(request: ClassificationRequest) -> ClassificationResponse:
        raise LlmAuthError("401")

    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier(bad_key)).execute(job.id, "w1")
    status = GetStatus(world.uow).execute("doc-1")
    assert status.status is RunStatus.FAILED and status.classification is not None
    assert status.classification.status is JobStatus.FAILED
    assert "authentication failed" in (status.classification.last_error or "")
    assert status.extraction is not None and status.extraction.last_error is None


def test_after_a_rerun_the_status_is_that_of_the_new_run_only(world: World) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.classification(SpyClassifier()).execute(job.id, "w1")
    new_run = world.submit("A different text.").run
    status = GetStatus(world.uow).execute("doc-1")
    assert (status.run_id, status.run_number, status.status) == (new_run.id, 2, RunStatus.PENDING)
    assert (status.processed_count, status.total_tokens) == (0, None)
    assert status.classification is None
    assert status.extraction is not None and status.extraction.status is JobStatus.PENDING


def test_stage_status_of_a_stage_that_does_not_exist_is_none() -> None:
    assert stage_status(None) is None


def test_stage_duration_counts_fractions_of_a_second(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    ended = job.created_at + timedelta(milliseconds=1250)
    finished = job.model_copy(update={"started_at": job.created_at, "ended_at": ended})
    status = stage_status(finished)
    assert status is not None and status.duration_seconds == 1.25


def test_a_stage_that_ended_without_ever_starting_has_no_duration(world: World) -> None:
    world.submit(TEXT)
    world.submit("Changed before any worker took it.")
    cancelled = next(j for j in world.state.jobs.values() if j.status is JobStatus.CANCELLED)
    status = stage_status(cancelled)
    assert status is not None
    assert (status.started_at, status.duration_seconds) == (None, None)
    assert status.ended_at == world.clock.now()


def test_failing_a_pending_job_fails_its_run_with_the_reason(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    world.clock.advance(4)
    assert FailJob(world.uow, world.clock, LEASE).execute(job.id, "w1", "spaCy model missing")
    failed, run = world.job(Stage.EXTRACTION), world.run()
    assert (failed.status, failed.last_error, failed.attempts) == (
        JobStatus.FAILED,
        "spaCy model missing",
        1,
    )
    assert (failed.lease_owner, failed.lease_expires_at) == (None, None)
    assert failed.started_at == failed.ended_at == world.clock.now()
    assert (run.status, run.completed_at) == (RunStatus.FAILED, world.clock.now())


def test_a_job_another_worker_is_running_cannot_be_failed_from_outside(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    with world.uow.begin() as tx:
        tx.jobs.claim(job.id, "busy-worker", world.clock.now(), LEASE)
    assert FailJob(world.uow, world.clock, LEASE).execute(job.id, "w1", "nope") is False
    untouched = world.job(Stage.EXTRACTION)
    assert (untouched.status, untouched.lease_owner, untouched.last_error) == (
        JobStatus.RUNNING,
        "busy-worker",
        None,
    )
    assert world.run().status is RunStatus.PENDING


def test_a_job_whose_lease_ran_out_can_be_failed(world: World) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    with world.uow.begin() as tx:
        tx.jobs.claim(job.id, "dead-worker", world.clock.now(), LEASE)
    world.clock.advance(LEASE + 1)
    assert FailJob(world.uow, world.clock, LEASE).execute(job.id, "w1", "worker died")
    assert world.job(Stage.EXTRACTION).status is JobStatus.FAILED


@pytest.mark.parametrize("finish", ["succeed", "fail"])
def test_a_finished_job_cannot_be_failed_again(world: World, finish: str) -> None:
    world.submit(TEXT)
    job = world.job(Stage.EXTRACTION)
    with world.uow.begin() as tx:
        tx.jobs.claim(job.id, "w1", world.clock.now(), LEASE)
        if finish == "succeed":
            tx.jobs.succeed(job.id, world.clock.now())
        else:
            tx.jobs.fail(job.id, world.clock.now(), "first reason")
    before = world.job(Stage.EXTRACTION)
    assert FailJob(world.uow, world.clock, LEASE).execute(job.id, "w2", "second reason") is False
    assert world.job(Stage.EXTRACTION) == before


def test_failing_an_unknown_job_reports_false(world: World) -> None:
    assert FailJob(world.uow, world.clock, LEASE).execute(uuid4(), "w1", "nope") is False
