"""Exceptions the application handles by type, independent of any provider."""

from docpipe.domain.entities import LlmUsage


class DomainError(Exception):
    """Base class for errors raised by the domain and application layers."""


class LeaseLost(DomainError):
    """The worker no longer owns its job: expired, cancelled or taken over."""


class DocumentNotFound(DomainError):
    pass


class TokenNotFound(DomainError):
    pass


class RequestNotSaved(DomainError):
    """The copy of a request could not be written, so the request was not accepted."""


class InvalidConfig(DomainError):
    """A configuration draft or golden case that must not be stored."""


class LlmError(DomainError):
    """Base class for classifier failures.

    Carries whatever was exchanged before the failure, so the trace can show it.
    """

    def __init__(
        self,
        message: str = "LLM call failed",
        *,
        raw_request: dict[str, object] | None = None,
        raw_response: dict[str, object] | None = None,
        usage: LlmUsage | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_request = raw_request
        self.raw_response = raw_response
        self.usage = usage


class LlmTimeout(LlmError):
    pass


class LlmRateLimited(LlmError):
    def __init__(
        self,
        message: str = "rate limited",
        retry_after: float | None = None,
        *,
        raw_request: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, raw_request=raw_request)
        self.retry_after = retry_after


class LlmUnavailable(LlmError):
    pass


class LlmAuthError(LlmError):
    pass


class LlmRefused(LlmError):
    pass


class LlmInvalidOutput(LlmError):
    pass
