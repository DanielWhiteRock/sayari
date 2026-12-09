"""Retrying one LLM call inside a budget, and recording every try."""

from collections.abc import Sequence

import pytest

from docpipe.application.llm_retry import call_with_budget
from docpipe.domain.entities import ClassificationRequest, ClassificationResponse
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
OK = "ok"


class Scripted:
    """Raises each scripted error in turn; an "ok" entry answers normally."""

    def __init__(self, script: Sequence[Exception | str]) -> None:
        self._script = list(script)
        self.calls = 0

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        self.calls += 1
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return respond(request)


def call(script: Sequence[Exception | str], budget: int = 3):  # type: ignore[no-untyped-def]
    classifier, sleeper = Scripted(script), RecordingSleeper()
    result = call_with_budget(classifier, REQUEST, budget, sleeper)
    return result, classifier, sleeper


def test_first_try_success_has_one_ok_attempt_and_no_sleep() -> None:
    result, classifier, sleeper = call([OK])
    assert result.response is not None and classifier.calls == 1 and sleeper.slept == []
    attempt = result.attempts[0]
    assert attempt.outcome is LlmOutcome.OK and attempt.error is None
    assert attempt.usage is not None and attempt.usage.input_tokens == 100
    assert attempt.raw_response == {"n": 3} and not result.exhausted and result.fatal is None


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (LlmTimeout("slow"), LlmOutcome.TIMEOUT),
        (LlmRateLimited("429"), LlmOutcome.RATE_LIMITED),
        (LlmUnavailable("503"), LlmOutcome.ERROR),
    ],
)
def test_transient_errors_are_retried_with_backoff(error: LlmError, outcome: LlmOutcome) -> None:
    result, classifier, sleeper = call([error, error, OK])
    assert result.response is not None and classifier.calls == 3
    assert [item.outcome for item in result.attempts] == [outcome, outcome, LlmOutcome.OK]
    assert sleeper.slept == [1.0, 2.0]


def test_budget_spent_returns_exhausted_without_a_response() -> None:
    result, classifier, sleeper = call([LlmTimeout("t")] * 5, budget=3)
    assert result.response is None and result.exhausted and result.fatal is None
    assert classifier.calls == 3 and len(result.attempts) == 3
    assert sleeper.slept == [1.0, 2.0]


def test_budget_of_one_never_sleeps() -> None:
    result, classifier, sleeper = call([LlmUnavailable("x")], budget=1)
    assert result.exhausted and classifier.calls == 1 and sleeper.slept == []


def test_rate_limit_honours_retry_after() -> None:
    _, _, sleeper = call([LlmRateLimited("429", retry_after=7.5), OK])
    assert sleeper.slept == [7.5]


def test_retry_after_is_capped() -> None:
    _, _, sleeper = call([LlmRateLimited("429", retry_after=86_400), OK])
    assert sleeper.slept == [60.0]


def test_invalid_output_is_retried_once_then_given_up_without_exhausting() -> None:
    result, classifier, sleeper = call([LlmInvalidOutput("bad"), LlmInvalidOutput("bad"), OK])
    assert result.response is None and not result.exhausted and classifier.calls == 2
    assert [item.outcome for item in result.attempts] == [LlmOutcome.INVALID_OUTPUT] * 2
    assert sleeper.slept == []


def test_invalid_output_then_valid_succeeds() -> None:
    result, classifier, _ = call([LlmInvalidOutput("bad"), OK])
    assert result.response is not None and classifier.calls == 2


def test_refusal_is_not_retried() -> None:
    result, classifier, _ = call([LlmRefused("no"), OK])
    assert result.response is None and not result.exhausted and classifier.calls == 1
    assert result.attempts[0].outcome is LlmOutcome.REFUSED


def test_auth_error_is_fatal_and_not_retried() -> None:
    result, classifier, sleeper = call([LlmAuthError("401"), OK])
    assert isinstance(result.fatal, LlmAuthError) and result.response is None
    assert classifier.calls == 1 and sleeper.slept == []
    assert result.attempts[0].outcome is LlmOutcome.ERROR


def test_other_llm_error_is_not_retried_and_exhausts() -> None:
    result, classifier, _ = call([LlmError("400 bad request"), OK])
    assert result.exhausted and classifier.calls == 1
    assert result.attempts[0].error == "400 bad request"


def test_failed_attempt_keeps_what_the_error_carried() -> None:
    usage = respond(REQUEST).usage
    error = LlmInvalidOutput("bad", raw_request={"a": 1}, raw_response={"b": 2}, usage=usage)
    result, _, _ = call([error, OK])
    first = result.attempts[0]
    assert (first.raw_request, first.raw_response, first.usage) == ({"a": 1}, {"b": 2}, usage)


def test_unexpected_exceptions_are_not_swallowed() -> None:
    with pytest.raises(ZeroDivisionError):
        call([ZeroDivisionError()])
