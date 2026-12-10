"""Concurrency scenarios against real processes: racing submissions and consistent progress."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

from tests.support.api_extra import json_lines, running_stack
from tests.support.stack import Stack, document

CLIENTS = 12
CALLS = (
    "select count(*) from llm_calls c join jobs j on j.id = c.job_id"
    " join runs r on r.id = j.run_id where r.document_id = :d"
)
RUNS = "select run_number, status from runs where document_id = :d order by run_number"
PRIVATE = "Octavia Brightwater wired $7,310,000 to Halcyon Meridian Trust in Reykjavik."


@pytest.fixture(scope="module")
def logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("concurrency-logs")


@pytest.fixture(scope="module")
def stack(database_url: str, engine: Engine, seeds_dir: Path, logs: Path) -> Iterator[Stack]:
    with running_stack(database_url, engine, seeds_dir, logs) as running:
        yield running


def post_together(stack: Stack, document_id: str, bodies: list[str]) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
        return list(pool.map(lambda body: stack.post(document_id, body), bodies))


def spans(stack: Stack, document_id: str) -> list[tuple[int, int]]:
    items = stack.tokens(document_id)["items"]
    return [(item["char_start"], item["char_end"]) for item in items]


def wait_for_change(stack: Stack, document_id: str, processed: int) -> None:
    def moved() -> bool:
        status = stack.status(document_id)
        return bool(status["processed_count"] != processed or status["status"] == "completed")

    stack.wait_until(moved, what="progress to move")


def test_identical_submissions_racing_each_other_create_one_run_processed_once(
    stack: Stack,
) -> None:
    replies = post_together(stack, "race-same", [document("medium")] * CLIENTS)
    assert {reply["run_id"] for reply in replies} == {replies[0]["run_id"]}
    assert {reply["run_number"] for reply in replies} == {1}
    assert [number for number, _ in stack.sql(RUNS, d="race-same")] == [1]

    final = stack.wait_completed("race-same")
    assert final["run_id"] == replies[0]["run_id"]
    assert (final["extraction"]["attempts"], final["classification"]["attempts"]) == (1, 1)
    found = spans(stack, "race-same")
    assert len(found) == len(set(found)) == final["total_tokens"]
    jobs = stack.sql(
        "select j.stage, count(*) from jobs j join runs r on r.id = j.run_id"
        " where r.document_id = 'race-same' group by j.stage order by j.stage"
    )
    assert jobs == [("classification", 1), ("extraction", 1)]


def test_different_texts_racing_for_one_document_leave_exactly_one_current_run(
    stack: Stack,
) -> None:
    bodies = [f"Version {index}. {document('small')}" for index in range(CLIENTS)]
    replies = post_together(stack, "race-diff", bodies)
    assert sorted(reply["run_number"] for reply in replies) == list(range(1, CLIENTS + 1))
    assert len({reply["run_id"] for reply in replies}) == CLIENTS
    winner = max(replies, key=lambda reply: reply["run_number"])

    final = stack.wait_completed("race-diff")
    assert (final["run_id"], final["run_number"]) == (winner["run_id"], CLIENTS)
    statuses = [status for _, status in stack.sql(RUNS, d="race-diff")]
    assert statuses == ["superseded"] * (CLIENTS - 1) + ["completed"]

    text = stack.http.get("/documents/race-diff/text").json()["text"]
    assert text == bodies[replies.index(winner)]
    tokens = stack.tokens("race-diff")["items"]
    assert tokens and all(text[t["char_start"] : t["char_end"]] == t["text"] for t in tokens)
    owners = stack.sql(
        "select distinct r.run_number from tokens t join runs r on r.id = t.run_id"
        " where r.document_id = 'race-diff'"
    )
    assert owners == [(CLIENTS,)], "tokens of a superseded run survived the race"


def test_posting_the_same_text_while_it_is_being_classified_changes_nothing(
    stack: Stack,
) -> None:
    first = stack.post("again", document("large"))
    stack.wait_until(lambda: int(stack.sql(CALLS, d="again")[0][0]) >= 2, what="two LLM calls")
    before = stack.status("again")
    replies = [stack.post("again", document("large")) for _ in range(3)]
    after = stack.status("again")

    assert all(reply["run_id"] == first["run_id"] for reply in replies)
    assert all(reply["status"] in ("classifying", "completed") for reply in replies)
    assert after["processed_count"] >= before["processed_count"] > 0, "progress was reset"
    final = stack.wait_completed("again")
    assert (final["extraction"]["attempts"], final["classification"]["attempts"]) == (1, 1)
    assert stack.sql(RUNS, d="again") == [(1, "completed")]
    found = spans(stack, "again")
    assert len(found) == len(set(found)) == final["total_tokens"]


def test_reported_progress_is_never_ahead_of_the_tokens_a_client_can_read(stack: Stack) -> None:
    stack.post("sandwich", document("large"))
    observed: list[tuple[int, int, int]] = []
    totals: set[int] = set()
    while True:
        before = stack.status("sandwich")
        pending = stack.tokens("sandwich", status="pending", limit=1)["total"]
        listed = stack.http.get("/documents", params={"limit": 500}).json()["items"]
        after = stack.status("sandwich")
        assert after["status"] != "failed" and after["failed_count"] == 0, after
        if before["total_tokens"] is not None:
            totals.add(before["total_tokens"])
            finished = before["total_tokens"] - pending
            observed.append((before["processed_count"], finished, after["processed_count"]))
            mine = next(item for item in listed if item["document_id"] == "sandwich")
            assert before["processed_count"] <= mine["processed_count"] <= after["processed_count"]
        if after["status"] == "completed":
            break
        wait_for_change(stack, "sandwich", after["processed_count"])
    assert all(low <= finished <= high for low, finished, high in observed), observed
    assert len(totals) == 1, "the total changed while classifying"
    total = totals.pop()
    assert any(0 < finished < total for _, finished, _ in observed), "never saw it midway"
    assert observed[-1][2] == total


def test_documents_processed_side_by_side_do_not_mix_their_tokens(stack: Stack) -> None:
    texts = {"mix-small": document("small"), "mix-medium": document("medium")}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda pair: stack.post(*pair), texts.items()))
    for name, text in texts.items():
        final = stack.wait_completed(name)
        tokens = stack.tokens(name)["items"]
        assert len(tokens) == final["total_tokens"] == final["processed_count"]
        assert all(text[t["char_start"] : t["char_end"]] == t["text"] for t in tokens), name
    across = stack.http.get("/tokens", params={"limit": 500, "nlp_entity_type": "PERSON"}).json()
    by_document: dict[str, set[str]] = {}
    for item in across["items"]:
        by_document.setdefault(item["document_id"], set()).add(item["text"])
    assert by_document["mix-small"] == {"John Smith"}
    assert "John Smith" not in by_document["mix-medium"]


def test_the_logs_of_every_process_carry_ids_and_never_document_or_token_text(
    stack: Stack, logs: Path
) -> None:
    posted = stack.post("private", PRIVATE)
    stack.wait_completed("private")
    names = {item["text"] for item in stack.tokens("private")["items"]}
    assert {"Octavia Brightwater", "Reykjavik"} <= names

    def finished() -> list[dict[str, Any]]:
        lines = json_lines((logs / "orchestrator.log").read_text())
        return [
            line for line in lines
            if line["event"] == "job finished" and line.get("document_id") == "private"
        ]  # fmt: skip

    stack.wait_until(lambda: len(finished()) == 2, timeout=30, what="both workers to log and exit")
    assert {line["stage"] for line in finished()} == {"extraction", "classification"}
    for line in finished():
        assert line["run_id"] == posted["run_id"] and line["status"] == "succeeded"
        assert line["level"] == "info" and line["timestamp"].endswith("Z")
    stack.http.post("/process", json={"document_id": "bad id", "text": PRIVATE})
    stack.http.get("/documents/private/text")
    output = (logs / "orchestrator.log").read_text() + (logs / "api.log").read_text()
    files = {path.name: path.read_text() for path in stack.log_files.glob("*.log")}
    assert {"api.log", "orchestrator.log", "worker.log"} <= set(files)
    events = {line["event"] for text in files.values() for line in json_lines(text)}
    stages = {"request accepted", "extraction finished", "classification batch", "job finished"}
    assert stages <= events, stages - events
    for word in ("Octavia", "Brightwater", "7,310,000", "Halcyon", "Meridian", "Reykjavik"):
        assert word not in output, f"{word!r} leaked into a log"
        for name, text in files.items():
            assert word not in text, f"{word!r} leaked into {name}"
