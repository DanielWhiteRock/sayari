"""A private copy of each request body, kept until its run is processed.

A file is written to a temporary name, flushed to disk and renamed, so a file with the
final name is always complete. A temporary file left by a crash is removed. The folder
holds document text: it is readable by the owner only and never part of the logs.
"""

import contextlib
import json
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

NAME = re.compile(r"^[A-Za-z0-9_-]+\.json$")
TEMP_SUFFIX = ".tmp"
# A temp file younger than this may belong to a request another process is still writing.
TEMP_GRACE_SECONDS = 60
REJECTED = "rejected"


class RequestFileStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def write(self, request_id: UUID, body: Mapping[str, object]) -> str:
        """Store the body as <request_id>.json and return the file name."""
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self._root, 0o700)
        name = f"{request_id}.json"
        temp = self._root / f"{name}{TEMP_SUFFIX}"
        descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(body, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, self._root / name)
        return name

    def read(self, name: str) -> bytes:
        return self._path(name).read_bytes()

    def pending(self) -> list[str]:
        """Every complete request file, oldest first. Old leftover temporary files are removed."""
        if not self._root.is_dir():
            return []
        cutoff = time.time() - TEMP_GRACE_SECONDS
        for leftover in self._root.glob(f"*{TEMP_SUFFIX}"):
            with contextlib.suppress(FileNotFoundError):
                if leftover.stat().st_mtime < cutoff:
                    leftover.unlink(missing_ok=True)
        files = [path for path in self._root.iterdir() if path.is_file() and NAME.match(path.name)]
        files.sort(key=lambda path: (path.stat().st_mtime_ns, path.name))
        return [path.name for path in files]

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)

    def reject(self, name: str) -> None:
        """Move a file that cannot be replayed aside, so a person can look at it."""
        aside = self._root / REJECTED
        aside.mkdir(mode=0o700, exist_ok=True)
        os.replace(self._path(name), aside / name)

    def _path(self, name: str) -> Path:
        if not NAME.match(name):
            raise ValueError("not a request file name")
        return self._root / name
