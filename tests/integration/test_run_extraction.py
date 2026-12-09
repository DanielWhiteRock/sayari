"""The extraction stage: resumable, idempotent, and it hands over to classification."""

from collections.abc import Callable
from uuid import UUID

import pytest
from sqlalchemy import text

from docpipe.application.extraction import RunExtraction
from docpipe.application.splitting import BoundarySplitter
from docpipe.application.submission import SubmitDocument
from docpipe.domain.config_models import RulerPattern, Ruleset, RulesetChanges
from docpipe.domain.entities import DocumentPart, ExtractedEntity
from docpipe.domain.enums import JobStatus, NlpConfidence, RunStatus, Stage
from docpipe.domain.ports import Extractor
from docpipe.domain.records import JobRecord, RunRecord
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.nlp.stub_extractor import StubExtractor
from tests.support.fakes import FakeClock
from tests.support.nlp import part

TEXT = (
    "Maria Lopez met Peter Novak. Invoice 48213 was paid. "
    "Laura Bianchi signed in Madrid. Total 7 items."
)
LEASE, MAX_ATTEMPTS, PART_CHARS = 15, 3, 40
Submitted = tuple[RunRecord, JobRecord]


class Boom(RuntimeError):
    pass


class ExplodingExtractor:
    """Fails on its n-th call, like a worker that dies part-way through."""

    def __init__(self, fail_on_call: int) -> None:
        self._fail_on_call = fail_on_call
        self.calls = 0

    def extract(self, piece: DocumentPart) -> list[ExtractedEntity]:
        self.calls += 1
        if self.calls == self._fail_on_call:
            raise Boom
        return StubExtractor().extract(piece)


def stub_for(_: Ruleset) -> Extractor:
    return StubExtractor()


def make(
    uow: SqlUnitOfWork,
    clock: FakeClock,
    extractor_for: Callable[[Ruleset], Extractor] = stub_for,
    part_chars: int = PART_CHARS,
) -> RunExtraction:
    return RunExtraction(
        uow, BoundarySplitter(part_chars), extractor_for, clock, LEASE, MAX_ATTEMPTS
    )


def submit(uow: SqlUnitOfWork, clock: FakeClock, body: str = TEXT) -> Submitted:
    run = SubmitDocument(uow, clock).execute("doc-1", body).run
    with uow.begin() as tx:
        return run, tx.jobs.for_run(run.id)[0]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def submitted(seeded: SqlUnitOfWork, clock: FakeClock) -> Submitted:
    return submit(seeded, clock)


def job_of(uow: SqlUnitOfWork, job_id: UUID) -> JobRecord:
    with uow.begin() as tx:
        return tx.jobs.get(job_id)


def run_of(uow: SqlUnitOfWork, run_id: UUID) -> RunRecord:
    with uow.begin() as tx:
        return tx.runs.get(run_id)


def stages(uow: SqlUnitOfWork, run_id: UUID) -> dict[Stage, JobStatus]:
    with uow.begin() as tx:
        return {job.stage: job.status for job in tx.jobs.for_run(run_id)}


def token_offsets(uow: SqlUnitOfWork) -> list[tuple[int, int]]:
    with uow.begin() as tx:
        rows = tx.connection.execute(
            text("select char_start, char_end from tokens order by char_start")
        )
        return [(row.char_start, row.char_end) for row in rows]


def expected_offsets(body: str = TEXT) -> list[tuple[int, int]]:
    return [(e.char_start, e.char_end) for e in StubExtractor().extract(part(body))]


def test_extraction_writes_tokens_and_enqueues_classification(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    run, job = submitted
    make(seeded, clock).execute(job.id, "w1")
    assert token_offsets(seeded) == expected_offsets() and len(expected_offsets()) == 8
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.CLASSIFYING and after.total_tokens == 8
    assert stages(seeded, run.id) == {
        Stage.EXTRACTION: JobStatus.SUCCEEDED,
        Stage.CLASSIFICATION: JobStatus.PENDING,
    }


def test_job_timestamps_and_checkpoint_are_recorded(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    started = clock.now()
    make(seeded, clock).execute(submitted[1].id, "w1")
    job = job_of(seeded, submitted[1].id)
    assert job.started_at == started and job.ended_at is not None
    assert job.checkpoint == len(TEXT) and job.lease_owner is None


def test_tokens_carry_text_band_tier_and_positions(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    make(seeded, clock).execute(submitted[1].id, "w1")
    with seeded.begin() as tx:
        rows = tx.connection.execute(text("select * from tokens order by char_start")).all()
    assert [row.text for row in rows][:3] == ["Maria Lopez", "Peter Novak", "Invoice"]
    assert all(TEXT[row.char_start : row.char_end] == row.text for row in rows)
    assert {(row.status, row.tier, row.nlp_confidence) for row in rows} == {("pending", 1, "low")}
    assert [row.sentence_number for row in rows] == [1, 1, 2, 2, 3, 3, 4, 4]
    assert all(row.classification is None and row.llm_call_id is None for row in rows)


def test_crash_after_first_part_resumes_without_duplicates(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    run, job = submitted
    exploding = ExplodingExtractor(fail_on_call=2)
    with pytest.raises(Boom):
        make(seeded, clock, lambda _: exploding).execute(job.id, "w1")
    first_part = BoundarySplitter(PART_CHARS).split(TEXT)[0]
    assert job_of(seeded, job.id).checkpoint == len(first_part.text)
    assert stages(seeded, run.id) == {Stage.EXTRACTION: JobStatus.RUNNING}
    assert 0 < len(token_offsets(seeded)) < 8
    clock.advance(LEASE + 1)
    counting = ExplodingExtractor(fail_on_call=99)
    make(seeded, clock, lambda _: counting).execute(job.id, "w2")
    assert token_offsets(seeded) == expected_offsets()
    assert job_of(seeded, job.id).attempts == 2
    assert counting.calls == len(BoundarySplitter(PART_CHARS).split(TEXT)) - 1
    assert run_of(seeded, run.id).total_tokens == 8


def test_a_second_worker_cannot_take_a_live_job(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    with pytest.raises(Boom):
        make(seeded, clock, lambda _: ExplodingExtractor(2)).execute(submitted[1].id, "w1")
    before = token_offsets(seeded)
    make(seeded, clock).execute(submitted[1].id, "w2")
    assert token_offsets(seeded) == before
    assert job_of(seeded, submitted[1].id).lease_owner == "w1"


def test_re_extracting_a_committed_part_is_absorbed_by_the_unique_key(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    run, job = submitted
    with pytest.raises(Boom):
        make(seeded, clock, lambda _: ExplodingExtractor(3)).execute(job.id, "w1")
    with seeded.begin() as tx:
        tx.connection.execute(text("update jobs set checkpoint = null"))
    clock.advance(LEASE + 1)
    make(seeded, clock).execute(job.id, "w2")
    assert token_offsets(seeded) == expected_offsets()
    assert run_of(seeded, run.id).total_tokens == 8


def test_document_with_no_entities_completes_with_zero_tokens(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    run, job = submit(seeded, clock, "nothing to see here, move along.")
    make(seeded, clock).execute(job.id, "w1")
    assert run_of(seeded, run.id).total_tokens == 0
    assert stages(seeded, run.id)[Stage.CLASSIFICATION] is JobStatus.PENDING


def test_empty_document_completes_with_zero_tokens(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    run, job = submit(seeded, clock, "")
    make(seeded, clock).execute(job.id, "w1")
    assert run_of(seeded, run.id).total_tokens == 0
    assert stages(seeded, run.id)[Stage.EXTRACTION] is JobStatus.SUCCEEDED


def test_non_ascii_text_keeps_offsets(seeded: SqlUnitOfWork, clock: FakeClock) -> None:
    body = "Zoë Müller paid 36 € in São Paulo. 🎉 Then Ünal Corp sent 1.250,00 zł — naïve! Łódź 7."
    _, job = submit(seeded, clock, body)
    make(seeded, clock, part_chars=40).execute(job.id, "w1")
    with seeded.begin() as tx:
        rows = tx.connection.execute(text("select text, char_start, char_end from tokens")).all()
    assert len(rows) >= 6
    assert all(body[row.char_start : row.char_end] == row.text for row in rows)
    assert token_offsets(seeded) == expected_offsets(body)


def test_cancelled_job_does_nothing(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    run, job = submitted
    with seeded.begin() as tx:
        tx.jobs.cancel_unfinished(run.id, clock.now())
    make(seeded, clock).execute(job.id, "w1")
    assert token_offsets(seeded) == []
    assert stages(seeded, run.id) == {Stage.EXTRACTION: JobStatus.CANCELLED}
    assert run_of(seeded, run.id).status is RunStatus.PENDING


def test_rerun_during_extraction_stops_the_old_worker_cleanly(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    old_run, job = submitted

    class RerunsMidway:
        def extract(self, piece: DocumentPart) -> list[ExtractedEntity]:
            if piece.base_offset > 0:
                SubmitDocument(seeded, clock).execute("doc-1", "A brand new text.")
            return StubExtractor().extract(piece)

    make(seeded, clock, lambda _: RerunsMidway()).execute(job.id, "w1")
    with seeded.begin() as tx:
        left = tx.connection.execute(
            text("select count(*) from tokens where run_id = :r"), {"r": old_run.id}
        ).scalar_one()
    assert left == 0
    assert stages(seeded, old_run.id) == {Stage.EXTRACTION: JobStatus.CANCELLED}
    assert run_of(seeded, old_run.id).status is RunStatus.SUPERSEDED


def test_attempt_limit_fails_job_and_run(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    run, job = submitted
    with seeded.begin() as tx:
        tx.connection.execute(text("update jobs set attempts = :n"), {"n": MAX_ATTEMPTS})
    make(seeded, clock).execute(job.id, "w1")
    failed = job_of(seeded, job.id)
    assert failed.status is JobStatus.FAILED and failed.attempts == MAX_ATTEMPTS + 1
    assert failed.last_error is not None and "attempt" in failed.last_error
    after = run_of(seeded, run.id)
    assert after.status is RunStatus.FAILED and after.completed_at is not None
    assert token_offsets(seeded) == []


def test_last_allowed_attempt_still_runs(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    with seeded.begin() as tx:
        tx.connection.execute(text("update jobs set attempts = :n"), {"n": MAX_ATTEMPTS - 1})
    make(seeded, clock).execute(submitted[1].id, "w1")
    assert job_of(seeded, submitted[1].id).status is JobStatus.SUCCEEDED


def test_uses_the_ruleset_version_pinned_on_the_run(
    seeded: SqlUnitOfWork, clock: FakeClock, submitted: Submitted
) -> None:
    with seeded.begin() as tx:
        extra = RulerPattern(label="PRODUCT", pattern="X", confidence=NlpConfidence.HIGH)
        draft = tx.config.create_ruleset_draft(RulesetChanges(add=[extra]), "ana")
        tx.config.activate_ruleset(draft.version)
    seen: list[Ruleset] = []

    def recording(ruleset: Ruleset) -> Extractor:
        seen.append(ruleset)
        return StubExtractor()

    make(seeded, clock, recording).execute(submitted[1].id, "w1")
    assert [ruleset.version for ruleset in seen] == [1]
    assert all(item.pattern != "X" for item in seen[0].patterns)


def test_high_and_review_bands_start_on_their_own_tiers(
    seeded: SqlUnitOfWork, clock: FakeClock
) -> None:
    class Banded:
        def extract(self, piece: DocumentPart) -> list[ExtractedEntity]:
            bands = [NlpConfidence.HIGH, NlpConfidence.LOW, NlpConfidence.REVIEW]
            found = StubExtractor().extract(piece)[:3]
            return [
                entity.model_copy(update={"nlp_confidence": band})
                for entity, band in zip(found, bands, strict=True)
            ]

    _, job = submit(seeded, clock, "Maria Lopez met Peter Novak in Madrid")
    make(seeded, clock, lambda _: Banded(), part_chars=1000).execute(job.id, "w1")
    with seeded.begin() as tx:
        rows = tx.connection.execute(
            text("select nlp_confidence, tier from tokens order by char_start")
        ).all()
    assert [(row.nlp_confidence, row.tier) for row in rows] == [
        ("high", 0), ("low", 1), ("review", 2),
    ]  # fmt: skip
