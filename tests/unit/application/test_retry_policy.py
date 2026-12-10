"""The retry policy in detail: how long to wait, what shares the budget, what is recorded."""

from collections.abc import Sequence

import pytest

from docpipe.application.llm_retry import (
    MAX_SLEEP_SECONDS,
    CallResult,
    call_with_budget,
    failed_attempt,
    ok_attempt,
    wait_before_retry,
)
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse, LlmUsage
from docpipe.domain.enums import LlmOutcome
from docpipe.domain.errors import (
    LlmAuthError,
    LlmError,
    LlmInvalidOutput,
    LlmRateLimited,
    LlmRefused,
    LlmTimeout,
    LlmUnavailable,
)
from tests.support.classification import respond
from tests.support.fakes import RecordingSleeper
from tests.support.llm import example_tokens, request_for

REQUEST = request_for(example_tokens())


class Scripted:
    """Raises each scripted error in turn; None answers normally."""

    def __init__(self, script: Sequence[LlmError | None]) -> None:
        self._script = list(script)
        self.calls = 0

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        self.calls += 1
        step = self._script.pop(0)
        if step is not None:
            raise step
        return respond(request)


def call(script: Sequence[LlmError | None], budget: int = 3) -> tuple[CallResult, int, list[float]]:
    classifier, sleeper = Scripted(script), RecordingSleeper()
    result = call_with_budget(classifier, REQUEST, budget, sleeper)
    return result, classifier.calls, sleeper.slept


@pytest.mark.parametrize(
    ("tries", "seconds"),
    [(1, 1.0), (2, 2.0), (3, 4.0), (6, 32.0), (7, 60.0), (20, 60.0)],
)
def test_backoff_doubles_from_one_second_and_stops_at_the_cap(tries: int, seconds: float) -> None:
    assert wait_before_retry(LlmTimeout("slow"), tries) == seconds
    assert seconds <= MAX_SLEEP_SECONDS


@pytest.mark.parametrize(
    ("retry_after", "seconds"),
    [(0.0, 0.0), (0.25, 0.25), (60.0, 60.0), (60.5, 60.0), (None, 4.0)],
)
def test_a_rate_limit_waits_what_the_server_asked_up_to_the_cap(
    retry_after: float | None, seconds: float
) -> None:
    error = LlmRateLimited("429", retry_after=retry_after)
    assert wait_before_retry(error, transient_tries=3) == seconds


@pytest.mark.parametrize("asked", [-1.0, float("nan"), float("-inf")])
def test_a_nonsense_retry_after_falls_back_to_the_backoff(asked: float) -> None:
    assert wait_before_retry(LlmRateLimited("429", retry_after=asked), transient_tries=2) == 2.0


def test_an_endless_retry_after_is_capped() -> None:
    wait = wait_before_retry(LlmRateLimited("429", retry_after=float("inf")), transient_tries=1)
    assert wait == 60.0


def test_a_rate_limit_without_retry_after_falls_back_to_backoff_per_try() -> None:
    script = [LlmRateLimited("429", retry_after=5.0), LlmRateLimited("429"), None]
    result, calls, slept = call(script, budget=5)
    assert result.response is not None and calls == 3
    assert slept == [5.0, 2.0]


def test_different_transient_errors_draw_on_the_same_budget() -> None:
    script = [LlmTimeout("t"), LlmRateLimited("429"), LlmUnavailable("503"), None]
    result, calls, slept = call(script, budget=3)
    assert result.exhausted and result.response is None and calls == 3
    assert [item.outcome for item in result.attempts] == [
        LlmOutcome.TIMEOUT,
        LlmOutcome.RATE_LIMITED,
        LlmOutcome.ERROR,
    ]
    assert slept == [1.0, 2.0]


def test_the_free_retry_of_an_invalid_answer_does_not_use_the_transient_budget() -> None:
    script = [LlmInvalidOutput("bad"), LlmTimeout("t"), LlmTimeout("t"), None]
    result, calls, slept = call(script, budget=3)
    assert result.response is not None and not result.exhausted and calls == 4
    assert slept == [1.0, 2.0]


def test_a_second_invalid_answer_ends_the_call_even_with_transient_errors_between() -> None:
    script = [LlmInvalidOutput("bad"), LlmTimeout("t"), LlmInvalidOutput("bad again"), None]
    result, calls, _ = call(script, budget=5)
    assert result.response is None and not result.exhausted and result.fatal is None
    assert calls == 3 and result.attempts[-1].error == "bad again"


def test_a_refusal_after_a_transient_error_ends_the_call_without_exhausting() -> None:
    result, calls, slept = call([LlmTimeout("t"), LlmRefused("no"), None])
    assert result.response is None and not result.exhausted and calls == 2
    assert slept == [1.0]


def test_wrong_credentials_after_a_transient_error_are_still_fatal() -> None:
    result, calls, _ = call([LlmUnavailable("503"), LlmAuthError("401"), None])
    assert isinstance(result.fatal, LlmAuthError) and not result.exhausted and calls == 2
    assert len(result.attempts) == 2


def test_no_wait_follows_the_try_that_spends_the_budget() -> None:
    _, calls, slept = call([LlmTimeout("t")] * 4, budget=4)
    assert calls == 4 and slept == [1.0, 2.0, 4.0]


def test_every_try_is_recorded_in_order_ending_with_the_answer() -> None:
    result, _, _ = call([LlmTimeout("first"), LlmUnavailable("second"), None])
    assert [(item.outcome, item.error) for item in result.attempts] == [
        (LlmOutcome.TIMEOUT, "first"),
        (LlmOutcome.ERROR, "second"),
        (LlmOutcome.OK, None),
    ]
    assert result.response is not None
    assert result.attempts[-1].raw_request == result.response.raw_request


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (LlmTimeout("x"), LlmOutcome.TIMEOUT),
        (LlmRateLimited("x"), LlmOutcome.RATE_LIMITED),
        (LlmInvalidOutput("x"), LlmOutcome.INVALID_OUTPUT),
        (LlmRefused("x"), LlmOutcome.REFUSED),
        (LlmUnavailable("x"), LlmOutcome.ERROR),
        (LlmAuthError("x"), LlmOutcome.ERROR),
        (LlmError("x"), LlmOutcome.ERROR),
    ],
)
def test_each_kind_of_failure_is_recorded_under_its_own_outcome(
    error: LlmError, outcome: LlmOutcome
) -> None:
    assert failed_attempt(error).outcome is outcome


def test_a_failed_try_without_any_exchange_records_only_its_message() -> None:
    record = failed_attempt(LlmTimeout("connect timed out"))
    assert record.error == "connect timed out"
    assert (record.usage, record.raw_request, record.raw_response) == (None, None, None)


def test_a_rate_limited_try_keeps_the_request_it_sent() -> None:
    record = failed_attempt(LlmRateLimited("429", 3.0, raw_request={"model": "m"}))
    assert (record.raw_request, record.raw_response, record.usage) == ({"model": "m"}, None, None)


def test_a_successful_try_records_what_the_response_reported() -> None:
    response = respond(REQUEST)
    record = ok_attempt(response)
    assert (record.outcome, record.error) == (LlmOutcome.OK, None)
    assert record.usage == LlmUsage(input_tokens=100, output_tokens=20, latency_ms=30)
    assert (record.raw_request, record.raw_response) == (response.raw_request, {"n": 3})
