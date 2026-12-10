"""One LLM call inside a retry budget, with a record of every try."""

import logging
from dataclasses import dataclass, field

from docpipe.domain.base import Frozen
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
from docpipe.domain.ports import Classifier, Sleeper

MAX_SLEEP_SECONDS = 60.0
log = logging.getLogger(__name__)
RETRYABLE = (LlmTimeout, LlmRateLimited, LlmUnavailable)
OUTCOMES: dict[type[LlmError], LlmOutcome] = {
    LlmTimeout: LlmOutcome.TIMEOUT,
    LlmRateLimited: LlmOutcome.RATE_LIMITED,
    LlmInvalidOutput: LlmOutcome.INVALID_OUTPUT,
    LlmRefused: LlmOutcome.REFUSED,
}


class AttemptRecord(Frozen):
    """What one try cost and how it ended; becomes one llm_calls row."""

    outcome: LlmOutcome
    error: str | None
    usage: LlmUsage | None
    raw_request: dict[str, object] | None
    raw_response: dict[str, object] | None


@dataclass
class CallResult:
    """The answer if there is one, and why not if there is none.

    No response and not exhausted: the model answered but unusably (invalid or refused).
    Exhausted: the model could not be reached within the budget.
    Fatal: the credentials are wrong, so no further call can work.
    """

    response: ClassificationResponse | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)
    exhausted: bool = False
    fatal: LlmAuthError | None = None


def failed_attempt(error: LlmError) -> AttemptRecord:
    return AttemptRecord(
        outcome=OUTCOMES.get(type(error), LlmOutcome.ERROR),
        error=str(error),
        usage=error.usage,
        raw_request=error.raw_request,
        raw_response=error.raw_response,
    )


def ok_attempt(response: ClassificationResponse) -> AttemptRecord:
    return AttemptRecord(
        outcome=LlmOutcome.OK,
        error=None,
        usage=response.usage,
        raw_request=response.raw_request,
        raw_response=response.raw_response,
    )


def wait_before_retry(error: LlmError, transient_tries: int) -> float:
    """The server's retry-after if it gave a usable one, otherwise 1s, 2s, 4s, ... Capped."""
    asked = error.retry_after if isinstance(error, LlmRateLimited) else None
    backoff = float(2 ** (transient_tries - 1))
    usable = asked is not None and asked >= 0  # false for a negative value and for NaN
    return min(asked if usable and asked is not None else backoff, MAX_SLEEP_SECONDS)


def call_with_budget(
    classifier: Classifier, request: ClassificationRequest, budget: int, sleeper: Sleeper
) -> CallResult:
    """Call the classifier, retrying what can be retried, at most `budget` transient tries."""
    result = CallResult()
    transient_tries = 0
    invalid_seen = False
    while True:
        try:
            result.response = classifier.classify(request)
        except LlmError as error:
            result.attempts.append(failed_attempt(error))
            if isinstance(error, LlmAuthError):
                result.fatal = error
                return result
            if isinstance(error, LlmInvalidOutput) and not invalid_seen:
                invalid_seen = True
                continue
            if isinstance(error, LlmRefused | LlmInvalidOutput):
                return result
            transient_tries += 1
            if not isinstance(error, RETRYABLE) or transient_tries >= budget:
                result.exhausted = True
                return result
            wait = wait_before_retry(error, transient_tries)
            log.warning(
                "llm retry",
                extra={
                    "outcome": OUTCOMES.get(type(error), LlmOutcome.ERROR).value,
                    "try": transient_tries,
                    "wait_s": wait,
                },
            )
            sleeper.sleep(wait)
        else:
            result.attempts.append(ok_attempt(result.response))
            return result
