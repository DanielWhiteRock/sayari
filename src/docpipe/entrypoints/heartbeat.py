"""Keeps a worker's lease alive from a background thread while the job runs."""

import threading
from collections.abc import Callable
from uuid import UUID

from docpipe.domain.ports import Clock
from docpipe.domain.repositories import UnitOfWork


class Heartbeat:
    def __init__(
        self, uow: UnitOfWork, job_id: UUID, owner: str, clock: Clock, lease_seconds: int,
        interval: float,
    ) -> None:  # fmt: skip
        self._uow = uow
        self._job_id = job_id
        self._owner = owner
        self._clock = clock
        self._lease_seconds = lease_seconds
        self._interval = interval
        self._held = False
        self.lost = False

    def beat_once(self) -> bool:
        """Extend the lease. A lease that was held and is now refused is lost."""
        try:
            with self._uow.begin() as tx:
                alive = tx.jobs.heartbeat(
                    self._job_id, self._owner, self._clock.now(), self._lease_seconds
                )
        except Exception:
            return False  # a database blip: try again next interval, the lease decides
        self.lost = self._held and not alive
        self._held = self._held or alive
        return alive

    def start(self, done: threading.Event, on_lost: Callable[[], None]) -> threading.Thread:
        """Beat every interval until `done` is set; call `on_lost` if the job is taken away."""

        def loop() -> None:
            while not done.wait(self._interval):
                self.beat_once()
                if self.lost and not done.is_set():
                    on_lost()
                    return

        thread = threading.Thread(target=loop, name="heartbeat", daemon=True)
        thread.start()
        return thread
