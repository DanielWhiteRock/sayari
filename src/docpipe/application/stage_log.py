"""Log lines shared by the stages. Ids, counts, durations and outcomes only, never text.

Application code logs with the standard library: the infrastructure renders the lines as
JSON with the ids bound by the worker (document, run, job, stage).
"""

import logging
from datetime import datetime

from docpipe.domain.enums import Stage
from docpipe.domain.ports import Clock
from docpipe.domain.records import JobRecord

log = logging.getLogger("docpipe.stages")


def ms_since(clock: Clock, start: datetime) -> int:
    return round((clock.now() - start).total_seconds() * 1000)


def job_failed(stage: Stage, job: JobRecord, attempts: int, reason: str) -> None:
    """A job that will not be retried: someone has to look. Critical."""
    log.critical(
        "job failed",
        extra={
            "stage": stage.value,
            "job_id": str(job.id),
            "run_id": str(job.run_id),
            "attempts": attempts,
            "reason": reason,
        },
    )
