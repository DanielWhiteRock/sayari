"""Which action a POST /process takes, as a pure decision."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from docpipe.application.submission import SubmitAction, decide_submission, text_sha256
from docpipe.domain.enums import RunStatus
from docpipe.domain.records import RunRecord

SAME = text_sha256("same text")
OTHER = text_sha256("other text")


def run(status: RunStatus = RunStatus.COMPLETED, failed_count: int = 0) -> RunRecord:
    return RunRecord(
        id=uuid4(),
        document_id="doc-1",
        run_number=1,
        text_sha256=SAME,
        size_bytes=9,
        status=status,
        total_tokens=10,
        processed_count=10,
        failed_count=failed_count,
        ruleset_version=1,
        ladder_version=1,
        created_at=datetime(2026, 12, 9, tzinfo=UTC),
        completed_at=None,
    )


def test_no_current_run_creates_one() -> None:
    assert decide_submission(None, False, SAME, False) is SubmitAction.CREATE


def test_no_current_run_with_force_still_creates() -> None:
    assert decide_submission(None, False, SAME, True) is SubmitAction.CREATE


@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.EXTRACTING, RunStatus.CLASSIFYING])
def test_same_text_in_progress_returns_the_run(status: RunStatus) -> None:
    assert decide_submission(run(status), False, SAME, False) is SubmitAction.RETURN


def test_same_text_cleanly_completed_returns_the_run() -> None:
    assert decide_submission(run(), False, SAME, False) is SubmitAction.RETURN


def test_changed_text_is_a_full_rerun() -> None:
    assert decide_submission(run(), False, OTHER, False) is SubmitAction.RERUN


def test_force_is_a_full_rerun_even_with_same_text() -> None:
    assert decide_submission(run(), False, SAME, True) is SubmitAction.RERUN


def test_changed_text_wins_over_retry() -> None:
    assert decide_submission(run(failed_count=3), True, OTHER, False) is SubmitAction.RERUN


def test_same_text_with_failed_tokens_retries() -> None:
    assert decide_submission(run(failed_count=2), False, SAME, False) is SubmitAction.RETRY


def test_same_text_with_failed_job_retries() -> None:
    assert decide_submission(run(RunStatus.FAILED), True, SAME, False) is SubmitAction.RETRY


def test_failed_run_status_alone_retries() -> None:
    assert decide_submission(run(RunStatus.FAILED), False, SAME, False) is SubmitAction.RETRY


def test_sha256_is_of_the_utf8_bytes() -> None:
    assert text_sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert text_sha256("é") != text_sha256("e") and len(text_sha256("é")) == 64
