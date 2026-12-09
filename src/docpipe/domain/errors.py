"""Exceptions the application handles by type, independent of any provider."""


class DomainError(Exception):
    """Base class for errors raised by the domain and application layers."""


class LeaseLost(DomainError):
    """The worker no longer owns its job: expired, cancelled or taken over."""


class DocumentNotFound(DomainError):
    pass


class LlmError(DomainError):
    """Base class for classifier failures."""


class LlmTimeout(LlmError):
    pass


class LlmRateLimited(LlmError):
    def __init__(self, message: str = "rate limited", retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LlmUnavailable(LlmError):
    pass


class LlmAuthError(LlmError):
    pass


class LlmRefused(LlmError):
    pass


class LlmInvalidOutput(LlmError):
    pass
