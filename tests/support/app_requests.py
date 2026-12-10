"""The in-memory requests repository, following the SQL one's rules."""

from collections.abc import Collection
from datetime import datetime
from uuid import UUID

from docpipe.domain import enums as en
from docpipe.domain import records as rec
from tests.support.app_state import Repository, put


class MemoryRequests(Repository):
    def add(self, new: rec.NewRequest) -> bool:
        if new.id in self._s.requests:
            return False
        self._s.requests[new.id] = rec.RequestRecord(**new.model_dump(), file_deleted_at=None)
        return True

    def get(self, request_id: UUID) -> rec.RequestRecord:
        return self._s.requests[request_id]

    def known_ids(self, ids: Collection[UUID]) -> set[UUID]:
        return {item for item in ids if item in self._s.requests}

    def files_for_status(self, status: en.RunStatus) -> list[rec.RequestRecord]:
        found = [
            item
            for item in self._s.requests.values()
            if item.file_deleted_at is None and self._s.runs[item.run_id].status is status
        ]
        return sorted(found, key=lambda item: (item.received_at, item.id))

    def mark_deleted(self, ids: Collection[UUID], now: datetime) -> None:
        for request_id in ids:
            put(self._s.requests, request_id, file_deleted_at=now)
