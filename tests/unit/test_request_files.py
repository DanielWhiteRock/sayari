"""Request files: a private copy of each request body, written so that it is whole or absent."""

import json
import os
import stat
import time
from pathlib import Path
from uuid import uuid4

import pytest

from docpipe.infrastructure.request_files import RequestFileStore

BODY = {"document_id": "doc-1", "text": "John Smith works at Acme Corp.", "force": False}


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_written_request_reads_back_as_the_same_body(tmp_path: Path) -> None:
    store = RequestFileStore(tmp_path / "requests")
    request_id = uuid4()
    name = store.write(request_id, BODY)
    assert name == f"{request_id}.json"
    assert json.loads(store.read(name)) == BODY
    assert store.pending() == [name]


def test_the_folder_and_files_are_private(tmp_path: Path) -> None:
    store = RequestFileStore(tmp_path / "requests")
    name = store.write(uuid4(), BODY)
    assert mode(tmp_path / "requests") == 0o700
    assert mode(tmp_path / "requests" / name) == 0o600


def test_an_old_half_written_temp_file_is_not_pending_and_is_removed(tmp_path: Path) -> None:
    store = RequestFileStore(tmp_path)
    old = tmp_path / f"{uuid4()}.json.tmp"
    old.write_text('{"document_id": "doc-')
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    kept = store.write(uuid4(), BODY)
    assert store.pending() == [kept]
    assert not old.exists()


def test_a_temp_file_still_being_written_is_left_alone(tmp_path: Path) -> None:
    """Another API process may be between its write and its rename."""
    store = RequestFileStore(tmp_path)
    fresh = tmp_path / f"{uuid4()}.json.tmp"
    fresh.write_text('{"document_id": "doc-')
    assert store.pending() == []
    assert fresh.exists()


def test_pending_lists_only_request_files_oldest_first(tmp_path: Path) -> None:
    store = RequestFileStore(tmp_path)
    first = store.write(uuid4(), BODY)
    second = store.write(uuid4(), BODY)
    (tmp_path / "notes.txt").write_text("not a request")
    (tmp_path / "rejected").mkdir(exist_ok=True)
    assert set(store.pending()) == {first, second}
    assert store.pending()[0] == first


def test_deleting_twice_is_fine(tmp_path: Path) -> None:
    store = RequestFileStore(tmp_path)
    name = store.write(uuid4(), BODY)
    store.delete(name)
    store.delete(name)
    assert store.pending() == []


def test_a_rejected_file_moves_aside_and_is_no_longer_pending(tmp_path: Path) -> None:
    store = RequestFileStore(tmp_path)
    name = store.write(uuid4(), BODY)
    store.reject(name)
    assert store.pending() == []
    assert (tmp_path / "rejected" / name).exists()


@pytest.mark.parametrize("name", ["../escape.json", "sub/x.json", "/etc/passwd", ""])
def test_a_name_outside_the_folder_is_refused(tmp_path: Path, name: str) -> None:
    store = RequestFileStore(tmp_path)
    with pytest.raises(ValueError, match="request file name"):
        store.read(name)
    with pytest.raises(ValueError, match="request file name"):
        store.delete(name)


def test_a_folder_that_cannot_be_created_raises_os_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        RequestFileStore(blocker / "requests").write(uuid4(), BODY)
