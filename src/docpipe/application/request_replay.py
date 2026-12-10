"""Replay the request files whose submission never reached the database.

The API writes a request's file before its transaction, and the transaction records the
request. A file without a record therefore belongs to a request the process stopped
before committing; it is submitted again. Submission is idempotent (the same text gives
the same run, and the request id is the record's key), so replaying twice is harmless.
"""

import logging
from collections.abc import Callable
from uuid import UUID

from docpipe.application.submission import SubmitDocument
from docpipe.domain.base import Frozen
from docpipe.domain.enums import RequestSource
from docpipe.domain.ports import Clock, RequestFiles
from docpipe.domain.records import RequestOrigin
from docpipe.domain.repositories import UnitOfWork

log = logging.getLogger(__name__)


class ReplayBody(Frozen):
    """A request body as the API validated it."""

    document_id: str
    text: str
    force: bool = False


class ReplayReport(Frozen):
    replayed: int
    rejected: int


Parse = Callable[[bytes], ReplayBody]


def request_id_of(name: str) -> UUID | None:
    try:
        return UUID(name.removesuffix(".json"))
    except ValueError:
        return None


class ReplayRequests:
    def __init__(
        self,
        uow: UnitOfWork,
        files: RequestFiles,
        clock: Clock,
        parse: Parse,
        fatal: tuple[type[Exception], ...] = (),
    ) -> None:
        """`fatal` errors (the database is down) stop the replay and leave every file in place;
        any other error is about one file, which moves aside so the rest still replay."""
        self._uow = uow
        self._files = files
        self._clock = clock
        self._parse = parse
        self._fatal = fatal

    def execute(self) -> ReplayReport:
        """Submit every file that has no record. A file that is not a valid request moves aside."""
        names = self._files.pending()
        ids = {name: request_id_of(name) for name in names}
        with self._uow.begin() as tx:
            known = tx.requests.known_ids([item for item in ids.values() if item is not None])
        replayed = rejected = 0
        for name, request_id in ids.items():
            if request_id in known:
                continue
            try:
                body = self._body(name) if request_id is not None else None
                if request_id is None or body is None:
                    raise ValueError("not a valid request")
                self._submit(request_id, name, body)
            except self._fatal:
                raise
            except Exception as error:  # one bad file must not block the others
                self._files.reject(name)
                log.critical(
                    "request replay rejected",
                    extra={"file_name": name, "error_type": type(error).__name__},
                )
                rejected += 1
                continue
            replayed += 1
        log.info("request replay finished", extra={"replayed": replayed, "rejected": rejected})
        return ReplayReport(replayed=replayed, rejected=rejected)

    def _body(self, name: str) -> ReplayBody | None:
        try:
            return self._parse(self._files.read(name))
        except ValueError:
            return None

    def _submit(self, request_id: UUID, name: str, body: ReplayBody) -> None:
        origin = RequestOrigin(request_id=request_id, file_name=name, source=RequestSource.REPLAY)
        result = SubmitDocument(self._uow, self._clock).execute(
            body.document_id, body.text, body.force, origin
        )
        log.info(
            "request replayed",
            extra={
                "document_id": body.document_id,
                "run_id": str(result.run.id),
                "request_id": str(request_id),
                "action": result.action.value,
            },
        )
