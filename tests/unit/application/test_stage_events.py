"""Every stage leaves log lines a person can follow: ids, counts, outcomes, never text.

Application code logs with the standard library (structlog is kept out of it); the
infrastructure renders those lines as JSON with the bound ids.
"""

import logging

import pytest

from docpipe.domain.enums import Stage
from docpipe.domain.errors import LlmAuthError, LlmRateLimited, LlmUnavailable
from tests.support.app_state import put
from tests.support.classification import SpyClassifier
from tests.unit.application.conftest import LOW, MAX_ATTEMPTS, PhraseExtractor, Phrases, World
from tests.unit.application.test_classification_failures import scripted

TEXT = "Ann ran. Bea sat. Cal ate. Dee hid."
NAMES: Phrases = {name: ("PERSON", LOW) for name in ("Ann", "Bea", "Cal", "Dee")}


@pytest.fixture(autouse=True)
def capture_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="docpipe")


def events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, object]]:
    return [record.__dict__ for record in caplog.records if record.getMessage() == name]


def levels(caplog: pytest.LogCaptureFixture) -> dict[str, str]:
    return {record.getMessage(): record.levelname for record in caplog.records}


def no_text_logged(caplog: pytest.LogCaptureFixture) -> None:
    for name in ("Ann", "Bea", "Cal", "Dee", "ran", "hid"):
        assert name not in caplog.text, name


def test_extraction_logs_its_start_and_its_token_count(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.extracted(TEXT, NAMES)
    started = events(caplog, "extraction started")
    finished = events(caplog, "extraction finished")
    run_id = str(world.run().id)
    assert started[0]["run_id"] == run_id and started[0]["attempt"] == 1
    assert finished[0]["run_id"] == run_id and finished[0]["tokens"] == 4
    assert "ms" in finished[0]
    no_text_logged(caplog)


def test_a_classification_batch_logs_tier_tokens_calls_and_outcomes(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    job = world.extracted(TEXT, NAMES)
    world.classification(SpyClassifier()).execute(job.id, "w1")
    batches = events(caplog, "classification batch")
    assert batches and all(batch["tier"] == 1 for batch in batches)
    assert sum(int(str(batch["tokens"])) for batch in batches) == 4
    assert all(batch["calls"] == 1 and "ms" in batch for batch in batches)
    assert events(caplog, "classification finished")[0]["run_id"] == str(world.run().id)
    no_text_logged(caplog)


def test_a_retried_call_logs_a_warning_with_its_outcome(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    job = world.extracted(TEXT, {"Ann": ("PERSON", LOW)})
    world.classification(scripted(LlmRateLimited("429", retry_after=2))).execute(job.id, "w1")
    [retry] = events(caplog, "llm retry")
    assert (retry["outcome"], retry["try"], retry["wait_s"]) == ("rate_limited", 1, 2.0)
    assert levels(caplog)["llm retry"] == "WARNING"


def test_retries_used_up_is_critical(world: World, caplog: pytest.LogCaptureFixture) -> None:
    job = world.extracted(TEXT, {"Ann": ("PERSON", LOW)})
    world.classification(scripted(*[LlmUnavailable("503")] * 9)).execute(job.id, "w1")
    [used_up] = events(caplog, "llm retries used up")
    assert used_up["tier"] == 1 and used_up["tokens"] == 1
    assert levels(caplog)["llm retries used up"] == "CRITICAL"


def test_wrong_credentials_fail_the_job_as_critical(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    job = world.extracted(TEXT, {"Ann": ("PERSON", LOW)})
    world.classification(scripted(LlmAuthError("401 bad key"))).execute(job.id, "w1")
    [failed] = events(caplog, "job failed")
    assert failed["stage"] == "classification" and failed["reason"] == "llm authentication"
    assert levels(caplog)["job failed"] == "CRITICAL"
    assert "bad key" not in caplog.text


@pytest.mark.parametrize("stage", [Stage.EXTRACTION, Stage.CLASSIFICATION])
def test_a_job_out_of_attempts_is_critical(
    world: World, caplog: pytest.LogCaptureFixture, stage: Stage
) -> None:
    if stage is Stage.EXTRACTION:
        world.submit(TEXT)
    else:
        world.extracted(TEXT, NAMES)
    job = world.job(stage)
    put(world.state.jobs, job.id, attempts=MAX_ATTEMPTS)
    if stage is Stage.EXTRACTION:
        world.extraction(PhraseExtractor(NAMES)).execute(job.id, "w1")
    else:
        world.classification(SpyClassifier()).execute(job.id, "w1")
    [failed] = events(caplog, "job failed")
    assert failed["stage"] == stage.value and failed["reason"] == "attempts used up"
    assert failed["attempts"] == MAX_ATTEMPTS + 1
    assert levels(caplog)["job failed"] == "CRITICAL"
