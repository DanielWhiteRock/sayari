"""Structured JSON logs on standard output and in a file per process.

Never pass document or token text, or a secret, to a logger.

Entrypoints and infrastructure log with structlog; application code logs with the
standard library's `logging` (the layer rules keep structlog out of it). Both go through
the root logger and one formatter, so every line has the same shape: `event`, `level`,
`timestamp` and the ids bound with `bind_context`.

The file is `<log_dir>/<process>.log`. Several worker processes append to the same file,
so it is not rotated here: the handler reopens the file when it is moved, and rotation
is left to logrotate or the platform.
"""

import logging
import sys
from logging.handlers import WatchedFileHandler
from pathlib import Path

import structlog
from structlog.typing import Processor

SHARED: list[Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.stdlib.add_log_level,
    structlog.processors.TimeStamper(fmt="iso", utc=True),
]


def _formatter() -> structlog.stdlib.ProcessorFormatter:
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=[*SHARED, structlog.stdlib.ExtraAdder()],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )


def _file_handler(process: str, log_dir: Path) -> logging.Handler | None:
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        return WatchedFileHandler(log_dir / f"{process}.log", encoding="utf-8")
    except OSError:
        return None


def configure_logging(
    process: str = "app", log_dir: Path | None = None, level: int = logging.INFO
) -> None:
    """Send every log line, structlog or standard library, to stdout and the process's file."""
    formatter = _formatter()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    file_handler = _file_handler(process, log_dir) if log_dir is not None else None
    if file_handler is not None:
        handlers.append(file_handler)
    root = logging.getLogger()
    for old in root.handlers:
        old.close()
    root.handlers[:] = []
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level)
    structlog.configure(
        processors=[*SHARED, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    if log_dir is not None and file_handler is None:
        get_logger().warning("log file not available", process=process)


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
