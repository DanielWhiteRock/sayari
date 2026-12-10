"""Recovery scenarios against real processes: killed workers and reruns in mid-flight."""

import os
import signal
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from tests.support.api_extra import process_is_gone, running_stack, worker_pid
from tests.support.stack import Stack, document

CALLS = (
    "select count(*) from llm_calls c join jobs j on j.id = c.job_id"
    " join runs r on r.id = j.run_id where r.document_id = :d"
)
RUN_TOKENS = "select count(*) from tokens where run_id = :r"


@pytest.fixture(scope="module")
def stack(
    database_url: str, engine: Engine, seeds_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Stack]:
    logs = tmp_path_factory.mktemp("recovery-logs")
    with running_stack(database_url, engine, seeds_dir, logs) as running:
        yield running


def llm_calls(stack: Stack, document_id: str) -> int:
    return int(stack.sql(CALLS, d=document_id)[0][0])


def kill_worker(stack: Stack, document_id: str, stage: str) -> int:
    """SIGKILL the worker of a stage as soon as it holds the job; return its pid."""
    found: list[int] = []

    def running() -> bool:
        pid = worker_pid(stack, document_id, stage)
        if pid is not None:
            found.append(pid)
        return bool(found)

    stack.wait_until(running, timeout=30, what=f"a {stage} worker to claim {document_id}")
    os.kill(found[0], signal.SIGKILL)
    stack.wait_until(lambda: process_is_gone(found[0]), timeout=10, what="the worker to die")
    return found[0]


def wait_for_fresh_progress(stack: Stack, document_id: str, calls: int, dead: list[int]) -> None:
    """Wait until a worker that is not one of the dead ones has made LLM calls up to `calls`."""

    def progressed() -> bool:
        pid = worker_pid(stack, document_id, "classification")
        return pid is not None and pid not in dead and llm_calls(stack, document_id) >= calls

    stack.wait_until(progressed, what=f"{calls} LLM calls for {document_id}")


def test_a_worker_killed_during_extraction_is_replaced_and_no_token_is_extracted_twice(
    stack: Stack,
) -> None:
    text = "\n\n".join([document("large")] * 8)
    stack.post("crash-extract", text)
    kill_worker(stack, "crash-extract", "extraction")
    orphaned = stack.status("crash-extract")
    assert orphaned["status"] == "extracting" and orphaned["extraction"]["status"] == "running"
    assert orphaned["extraction"]["attempts"] == 1 and orphaned["classification"] is None

    stack.wait_until(
        lambda: stack.status("crash-extract")["extraction"]["status"] == "succeeded",
        timeout=60,
        what="a second worker to finish the extraction",
    )
    recovered = stack.status("crash-extract")
    assert recovered["extraction"]["attempts"] == 2
    assert recovered["extraction"]["last_error"] is None
    spans = stack.sql(
        "select t.char_start, t.char_end, t.text from tokens t"
        " join runs r on r.id = t.run_id where r.document_id = 'crash-extract'"
    )
    assert len(spans) == recovered["total_tokens"] > 500
    assert len({(start, end) for start, end, _ in spans}) == len(spans), "a span was stored twice"
    assert all(text[start:end] == token for start, end, token in spans)
    halves = [sum(1 for start, _, _ in spans if (start < len(text) // 2) is first)
              for first in (True, False)]  # fmt: skip
    assert min(halves) > 200, "both the part before and the part after the crash were extracted"

    replaced = stack.post("crash-extract", document("small"))
    assert replaced["run_number"] == 2
    assert stack.wait_completed("crash-extract")["total_tokens"] == 6


def test_a_forced_rerun_in_mid_classification_replaces_the_run_and_retires_its_tokens(
    stack: Stack,
) -> None:
    first = stack.post("force-mid", document("large"))
    stack.wait_until(lambda: llm_calls(stack, "force-mid") >= 2, what="two LLM calls")
    old_pid = worker_pid(stack, "force-mid", "classification")
    classified = stack.tokens("force-mid", status="classified")["items"]
    assert old_pid is not None and classified
    old_token = classified[0]["id"]
    assert stack.http.get(f"/tokens/{old_token}/trace").status_code == 200

    forced = stack.post("force-mid", document("large"), force=True)
    assert forced["run_number"] == 2 and forced["run_id"] != first["run_id"]
    gone = stack.http.get(f"/tokens/{old_token}/trace")
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "not_found"
    assert stack.sql(RUN_TOKENS, r=first["run_id"]) == [(0,)]

    stack.wait_until(lambda: process_is_gone(old_pid), timeout=15, what="the old worker to stop")
    final = stack.wait_completed("force-mid")
    assert final["run_id"] == forced["run_id"]
    assert (final["extraction"]["attempts"], final["classification"]["attempts"]) == (1, 1)
    assert stack.sql(RUN_TOKENS, r=first["run_id"]) == [(0,)], "the stopped worker wrote tokens"
    current = stack.tokens("force-mid")["items"]
    assert len(current) == final["total_tokens"] == final["processed_count"]
    assert old_token not in {item["id"] for item in current}
    runs = stack.sql(
        "select run_number, status from runs where document_id = 'force-mid' order by 1"
    )
    assert runs == [(1, "superseded"), (2, "completed")]


def test_a_worker_killed_twice_still_finishes_without_reclassifying_finished_tokens(
    stack: Stack,
) -> None:
    stack.post("crash-twice", document("large"))
    done_sql = (
        "select t.id, t.classified_at from tokens t join runs r on r.id = t.run_id"
        " where r.document_id = 'crash-twice' and t.status = 'classified'"
    )
    kept: dict[object, object] = {}
    killed: list[int] = []
    for _ in range(2):
        wait_for_fresh_progress(stack, "crash-twice", llm_calls(stack, "crash-twice") + 2, killed)
        killed.append(kill_worker(stack, "crash-twice", "classification"))
        snapshot = {token: when for token, when in stack.sql(done_sql)}
        assert all(snapshot[token] == when for token, when in kept.items())
        assert len(snapshot) > len(kept), "each attempt made progress before it was killed"
        kept = snapshot

    final = stack.wait_completed("crash-twice")
    assert final["classification"]["attempts"] == 3 and final["extraction"]["attempts"] == 1
    assert final["processed_count"] == final["total_tokens"] and final["failed_count"] == 0
    after = {token: when for token, when in stack.sql(done_sql)}
    assert all(after[token] == when for token, when in kept.items())
    assert len(set(killed)) == 2


def test_documents_submitted_while_a_worker_is_dead_are_not_held_up_by_it(stack: Stack) -> None:
    stack.post("victim", document("large"))
    stack.wait_until(lambda: llm_calls(stack, "victim") >= 1, what="the first LLM call")
    kill_worker(stack, "victim", "classification")
    stack.post("bystander", document("small"))
    bystander = stack.wait_completed("bystander", timeout=30)
    assert bystander["total_tokens"] == 6
    victim = stack.wait_completed("victim")
    assert victim["classification"]["attempts"] == 2
    assert bystander["classification"]["ended_at"] < victim["classification"]["ended_at"]
