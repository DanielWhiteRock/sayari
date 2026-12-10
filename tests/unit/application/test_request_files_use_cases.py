"""Replay and cleanup of request files, on the in-memory pipeline with a fake file store."""

import json
from collections.abc import Mapping
from uuid import UUID, uuid4

import pytest

from docpipe.application.request_cleanup import DeleteRequestFiles
from docpipe.application.request_replay import ReplayBody, ReplayRequests
from docpipe.domain.enums import RequestSource, RunStatus
from tests.support.app_state import put
from tests.unit.application.conftest import World


class MemoryFiles:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.rejected: list[str] = []

    def write(self, request_id: UUID, body: Mapping[str, object]) -> str:
        name = f"{request_id}.json"
        self.files[name] = json.dumps(body).encode()
        return name

    def read(self, name: str) -> bytes:
        return self.files[name]

    def pending(self) -> list[str]:
        return list(self.files)

    def delete(self, name: str) -> None:
        self.files.pop(name, None)

    def reject(self, name: str) -> None:
        self.rejected.append(name)
        self.files.pop(name)


def parse(raw: bytes) -> ReplayBody:
    return ReplayBody.model_validate_json(raw)


def replay(world: World, files: MemoryFiles) -> ReplayRequests:
    return ReplayRequests(world.uow, files, world.clock, parse)


@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.EXTRACTING, RunStatus.CLASSIFYING])
def test_cleanup_refuses_a_run_that_is_not_finished(world: World, status: RunStatus) -> None:
    with pytest.raises(ValueError, match="only finished runs"):
        DeleteRequestFiles(world.uow, MemoryFiles(), world.clock).execute(status)


def test_a_replayed_file_is_recorded_with_source_replay(world: World) -> None:
    files = MemoryFiles()
    request_id = uuid4()
    files.write(request_id, {"document_id": "doc-1", "text": "Acme Corp is in Lisbon."})
    report = replay(world, files).execute()
    assert (report.replayed, report.rejected) == (1, 0)
    stored = world.state.requests[request_id]
    assert stored.source is RequestSource.REPLAY and stored.document_id == "doc-1"


def test_cleanup_deletes_only_files_of_the_status_and_marks_them(world: World) -> None:
    files = MemoryFiles()
    replay(world, files).execute()
    for document_id in ("doc-1", "doc-2"):
        files.write(uuid4(), {"document_id": document_id, "text": f"Acme Corp {document_id}."})
    replay(world, files).execute()
    done = world.run("doc-1")
    put(world.state.runs, done.id, status=RunStatus.COMPLETED)
    assert DeleteRequestFiles(world.uow, files, world.clock).execute(RunStatus.COMPLETED) == 1
    left = [json.loads(body)["document_id"] for body in files.files.values()]
    assert left == ["doc-2"]


class Poison(Exception):
    pass


class Outage(Exception):
    pass


def test_a_file_that_fails_is_moved_aside_and_the_others_still_replay(world: World) -> None:
    files = MemoryFiles()
    bad = files.write(uuid4(), {"document_id": "doc-1", "text": "Acme Corp."})
    files.write(uuid4(), {"document_id": "doc-2", "text": "Acme Corp again."})

    def parse_or_fail(raw: bytes) -> ReplayBody:
        body = parse(raw)
        if body.document_id == "doc-1":
            raise Poison
        return body

    report = ReplayRequests(world.uow, files, world.clock, parse_or_fail, (Outage,)).execute()
    assert (report.replayed, report.rejected) == (1, 1)
    assert files.rejected == [bad]


def test_an_outage_stops_the_replay_and_leaves_the_files(world: World) -> None:
    files = MemoryFiles()
    files.write(uuid4(), {"document_id": "doc-1", "text": "Acme Corp."})

    def down(raw: bytes) -> ReplayBody:
        raise Outage

    with pytest.raises(Outage):
        ReplayRequests(world.uow, files, world.clock, down, (Outage,)).execute()
    assert files.rejected == [] and len(files.files) == 1
