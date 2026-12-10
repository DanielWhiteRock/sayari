"""Delete the request copies of finished runs: they will never be replayed."""

import logging

from docpipe.domain.enums import RunStatus
from docpipe.domain.ports import Clock, RequestFiles
from docpipe.domain.repositories import UnitOfWork

log = logging.getLogger(__name__)
FINISHED = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.SUPERSEDED})


class DeleteRequestFiles:
    def __init__(self, uow: UnitOfWork, files: RequestFiles, clock: Clock) -> None:
        self._uow = uow
        self._files = files
        self._clock = clock

    def execute(self, status: RunStatus) -> int:
        """Delete the files of requests whose run has this finished status; return how many.

        Files go first and the records are marked after, so a stop in between leaves
        records that the next call marks (deleting a missing file is fine).
        """
        if status not in FINISHED:
            raise ValueError(f"only finished runs can lose their request files, not {status}")
        with self._uow.begin() as tx:
            found = tx.requests.files_for_status(status)
        for request in found:
            self._files.delete(request.file_name)
        with self._uow.begin() as tx:
            tx.requests.mark_deleted([request.id for request in found], self._clock.now())
        log.info("request files deleted", extra={"status": status.value, "deleted": len(found)})
        return len(found)
