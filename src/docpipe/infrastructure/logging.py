"""Structured JSON logs on standard output. Never pass document or token text to a logger."""

import logging
import sys

import structlog


def configure_logging(level: int = logging.INFO) -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )


def bind_context(**values: object) -> None:
    """Attach ids (document_id, run_id, job_id, stage) to every later log line."""
    structlog.contextvars.bind_contextvars(**{key: str(value) for key, value in values.items()})


def get_logger() -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.get_logger()
    return logger


def error_fields(error: BaseException) -> dict[str, str]:
    """What is safe to log about an error: its type only.

    Driver and SDK messages can contain SQL parameters, document text or connection
    strings, so the message is left out.
    """
    return {"error_type": type(error).__name__}
