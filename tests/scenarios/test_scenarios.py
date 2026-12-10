"""The assignment's six demo scenarios, against real processes and a real database.

The LLM is the deterministic stub with a delay, so the timing is controlled.
"""

import os
import signal
import time

from tests.support.stack import Stack, document

CALLS = "select count(*) from llm_calls c join jobs j on j.id = c.job_id join runs r on r.id = j.run_id where r.document_id = :d"  # noqa: E501
FINAL = ("classified", "needs_review", "failed")


def llm_calls(stack: Stack, document_id: str) -> int:
    return int(stack.sql(CALLS, d=document_id)[0][0])


def attempts(stack: Stack, document_id: str) -> dict[str, int]:
    status = stack.status(document_id)
    return {stage: status[stage]["attempts"] for stage in ("extraction", "classification")}


def classification_worker_pid(stack: Stack, document_id: str) -> int:
    owner = stack.sql(
        "select j.lease_owner from jobs j join runs r on r.id = j.run_id"
        " where r.document_id = :d and j.stage = 'classification' and j.status = 'running'",
        d=document_id,
    )[0][0]
    return int(str(owner).rpartition(":")[2])


def test_happy_path(live_stack: Stack) -> None:
    posted = live_stack.post("happy", document("small"))
    assert posted["status"] == "pending" and posted["run_number"] == 1
    final = live_stack.wait_completed("happy")
    assert final["processed_count"] == final["total_tokens"] == 6 and final["failed_count"] == 0
    for stage in ("extraction", "classification"):
        assert final[stage]["status"] == "succeeded" and final[stage]["duration_seconds"] >= 0
    labels = {item["text"]: item["classification"] for item in live_stack.tokens("happy")["items"]}
    assert labels["John Smith"] == "PERSON" and labels["Acme Corp"] == "COMPANY"
    assert labels["123 Main St"] == "ADDRESS" and len(labels) == 6


def test_progress_is_visible_while_processing(live_stack: Stack) -> None:
    live_stack.post("progress", document("large"))
    seen: list[int] = []
    total = None
    while True:
        status = live_stack.status("progress")
        seen.append(status["processed_count"])
        total = status["total_tokens"] or total
        if status["status"] == "completed":
            break
        assert status["status"] != "failed", status
        time.sleep(0.05)
    assert seen == sorted(seen) and len(set(seen)) >= 4
    assert seen[0] == 0 and seen[-1] == total and total is not None and total >= 100
    assert any(0 < count < total for count in seen)


def test_kill_mid_classification_then_resume(live_stack: Stack) -> None:
    live_stack.post("kill", document("large"))
    live_stack.wait_until(lambda: llm_calls(live_stack, "kill") >= 2, what="two LLM calls")
    pid = classification_worker_pid(live_stack, "kill")
    os.kill(pid, signal.SIGKILL)
    done_sql = (
        "select t.id, t.classified_at, t.llm_call_id from tokens t join runs r on r.id = t.run_id"
        " where r.document_id = 'kill' and t.status = 'classified' order by t.id"
    )
    before = live_stack.sql(done_sql)
    calls_before = llm_calls(live_stack, "kill")
    midway = live_stack.status("kill")
    assert 0 < midway["processed_count"] < midway["total_tokens"]
    assert midway["status"] == "classifying" and len(before) == midway["processed_count"]

    final = live_stack.wait_completed("kill")
    after = {row[0]: row for row in live_stack.sql(done_sql)}
    assert all(after[row[0]] == row for row in before)
    assert final["processed_count"] == final["total_tokens"] == len(after)
    assert attempts(live_stack, "kill") == {"extraction": 1, "classification": 2}
    remaining = final["total_tokens"] - len(before)
    assert 0 < remaining < final["total_tokens"]
    new_calls = llm_calls(live_stack, "kill") - calls_before
    assert 1 <= new_calls <= remaining // 10 + 2
    finished = [str(row[0]) for row in before]
    unfinished = [key for key in after if str(key) not in set(finished)]
    resent = "select count(*) from llm_traces tr join llm_calls c on c.id = tr.llm_call_id"
    resent += " where c.created_at > :killed and tr.request::text like any(:patterns)"
    killed = max(row[1] for row in before)
    asked_again = live_stack.sql(resent, killed=killed, patterns=[f"%{key}%" for key in finished])
    assert asked_again == [(0,)], "a token finished before the kill was sent to the LLM again"
    asked_now = live_stack.sql(resent, killed=killed, patterns=[f"%{unfinished[0]}%"])
    assert asked_now[0][0] >= 1, "the check must see the tokens that were sent after the kill"


def test_full_rerun_replaces_everything(live_stack: Stack) -> None:
    live_stack.post("rerun", document("medium"))
    first = live_stack.wait_completed("rerun")
    old_ids = {item["id"] for item in live_stack.tokens("rerun")["items"]}
    assert live_stack.post("rerun", document("medium"))["run_id"] == first["run_id"]

    forced = live_stack.post("rerun", document("medium"), force=True)
    assert forced["run_number"] == 2 and forced["run_id"] != first["run_id"]
    second = live_stack.wait_completed("rerun")
    new_ids = {item["id"] for item in live_stack.tokens("rerun")["items"]}
    assert len(new_ids) == len(old_ids) == second["total_tokens"] and new_ids.isdisjoint(old_ids)
    assert attempts(live_stack, "rerun") == {"extraction": 1, "classification": 1}
    runs = live_stack.sql(
        "select run_number, status from runs where document_id = 'rerun' order by run_number"
    )
    assert runs == [(1, "superseded"), (2, "completed")]
    leftover = live_stack.sql("select count(*) from tokens where run_id = :r", r=first["run_id"])
    assert leftover == [(0,)]


def test_rerun_with_new_text_while_classifying_stops_the_old_worker(live_stack: Stack) -> None:
    live_stack.post("midrerun", document("large"))
    live_stack.wait_until(lambda: llm_calls(live_stack, "midrerun") >= 1, what="first LLM call")
    old_pid = classification_worker_pid(live_stack, "midrerun")
    posted = live_stack.post("midrerun", document("small"))
    assert posted["run_number"] == 2
    final = live_stack.wait_completed("midrerun")
    assert final["run_number"] == 2 and final["total_tokens"] == 6
    texts = {item["text"] for item in live_stack.tokens("midrerun")["items"]}
    assert "John Smith" in texts and "Helen Marlowe" not in texts
    stray = "select count(*) from tokens t join runs r on r.id = t.run_id where r.document_id = 'midrerun' and r.run_number = 1"  # noqa: E501
    assert live_stack.sql(stray) == [(0,)]

    def old_worker_gone() -> bool:
        try:
            os.kill(old_pid, 0)
        except ProcessLookupError:
            return True
        return False

    live_stack.wait_until(old_worker_gone, timeout=15, what="the superseded worker to exit")


def test_three_documents_concurrently(live_stack: Stack) -> None:
    names = ["concurrent-a", "concurrent-b", "concurrent-c"]
    for name in names:
        live_stack.post(name, document("large"))
    finals = [live_stack.wait_completed(name) for name in names]
    starts = [final["classification"]["started_at"] for final in finals]
    ends = [final["classification"]["ended_at"] for final in finals]
    assert max(starts) < min(ends), "the three classification stages did not overlap in time"
    totals = {final["total_tokens"] for final in finals}
    assert len(totals) == 1 and all(f["processed_count"] == f["total_tokens"] for f in finals)
    for name in names:
        assert live_stack.tokens(name)["total"] == finals[0]["total_tokens"]
    owners = live_stack.sql(
        "select count(distinct t.run_id) from tokens t join runs r on r.id = t.run_id"
        " where r.document_id like 'concurrent-%'"
    )
    assert owners == [(3,)]


def test_query_tokens(live_stack: Stack) -> None:
    live_stack.post("query", document("medium"))
    live_stack.wait_completed("query")
    people = live_stack.tokens("query", classification="PERSON")
    names = {item["text"] for item in people["items"]}
    assert {"Margaret Osei", "Priya Raman", "Daniel Verhoeven"} <= names
    assert all(item["classification"] == "PERSON" for item in people["items"])
    money = {item["text"] for item in live_stack.tokens("query", classification="MONEY")["items"]}
    assert "$48.5 million" in money
    everything = live_stack.tokens("query")
    assert everything["total"] == len(everything["items"]) > len(people["items"])
    assert all(item["status"] in FINAL for item in everything["items"])
    across = live_stack.http.get("/tokens", params={"classification": "ADDRESS", "limit": 500})
    documents = {item["document_id"] for item in across.json()["items"]}
    assert "query" in documents and len(documents) >= 2
    token_id = people["items"][0]["id"]
    trace = live_stack.http.get(f"/tokens/{token_id}/trace").json()
    assert trace["calls"] and trace["calls"][0]["request"] and trace["calls"][0]["response"]
