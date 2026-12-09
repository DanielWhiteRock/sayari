"""The real clock and the real sleep."""

import time
from datetime import UTC, datetime


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class RealSleeper:
    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
