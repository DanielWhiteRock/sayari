"""POST /process again: what is returned, retried or rerun at each point of a document's life."""

from fastapi.testclient import TestClient

from docpipe.domain.enums import Stage
from docpipe.entrypoints.wiring import build_classification
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.settings import Settings
from tests.integration.api.conftest import EXAMPLE, LONGER, Unauthorised
from tests.support.api_extra import get_json, run_classification, run_extraction, submit
from tests.support.classification import rows

OTHER = "Peter Novak moved to Madrid in 2024."
JOBS = (
    "select r.run_number, j.stage, j.status from jobs j join runs r on r.id = j.run_id"
    " order by r.run_number, j.stage"
)
RUNS = "select run_number, status from runs where document_id = :d order by run_number"


def test_a_new_document_is_run_one_pending_with_nothing_processed(client: TestClient) -> None:
    posted = submit(client, "doc-1", EXAMPLE)
    assert (posted["run_number"], posted["status"]) == (1, "pending")
    status = get_json(client, "/documents/doc-1/status")
    assert status["run_id"] == posted["run_id"]
    assert (status["processed_count"], status["total_tokens"]) == (0, None)


def test_the_same_text_again_while_pending_creates_no_second_run_or_job(
    client: TestClient, seeded: SqlUnitOfWork
) -> None:
    first = submit(client, "doc-1", EXAMPLE)
    for _ in range(3):
        again = submit(client, "doc-1", EXAMPLE)
        assert (again["run_id"], again["run_number"], again["status"]) == (
            first["run_id"], 1, "pending",
        )  # fmt: skip
    assert rows(seeded, JOBS) == [(1, "extraction", "pending")]
    assert get_json(client, "/documents")["total"] == 1


def test_the_same_text_again_while_classifying_returns_the_run_in_flight(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    first = submit(client, "doc-1", LONGER)
    run_extraction(seeded, settings, first["run_id"])
    token_ids = rows(seeded, "select id from tokens order by id")
    again = submit(client, "doc-1", LONGER)
    assert (again["run_id"], again["status"]) == (first["run_id"], "classifying")
    assert rows(seeded, "select id from tokens order by id") == token_ids
    assert rows(seeded, JOBS) == [(1, "classification", "pending"), (1, "extraction", "succeeded")]


def test_text_that_differs_only_in_whitespace_or_case_is_a_different_text(
    client: TestClient,
) -> None:
    submit(client, "doc-1", EXAMPLE)
    variants = [EXAMPLE + " ", EXAMPLE + "\n", EXAMPLE.lower(), " " + EXAMPLE]
    numbers = [submit(client, "doc-1", text)["run_number"] for text in variants]
    assert numbers == [2, 3, 4, 5]
    assert submit(client, "doc-1", variants[-1])["run_number"] == 5


def test_going_back_to_an_earlier_text_is_a_new_run_not_a_return_to_the_old_one(
    client: TestClient,
) -> None:
    first = submit(client, "doc-1", EXAMPLE)
    submit(client, "doc-1", OTHER)
    back = submit(client, "doc-1", EXAMPLE)
    assert back["run_number"] == 3 and back["run_id"] != first["run_id"]
    assert get_json(client, "/documents/doc-1/text")["text"] == EXAMPLE


def test_new_text_while_pending_cancels_the_waiting_job_and_queues_a_new_one(
    client: TestClient, seeded: SqlUnitOfWork
) -> None:
    submit(client, "doc-1", EXAMPLE)
    second = submit(client, "doc-1", OTHER)
    assert (second["run_number"], second["status"]) == (2, "pending")
    assert rows(seeded, JOBS) == [(1, "extraction", "cancelled"), (2, "extraction", "pending")]
    assert rows(seeded, RUNS, d="doc-1") == [(1, "superseded"), (2, "pending")]


def test_new_text_while_classifying_discards_the_tokens_and_resets_progress(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    first = submit(client, "doc-1", LONGER)
    run_extraction(seeded, settings, first["run_id"])
    midway = get_json(client, "/documents/doc-1/status")
    assert midway["status"] == "classifying" and midway["total_tokens"] > 0
    assert get_json(client, "/documents/doc-1/tokens")["total"] == midway["total_tokens"]

    second = submit(client, "doc-1", OTHER)
    status = get_json(client, "/documents/doc-1/status")
    assert status["run_id"] == second["run_id"] and status["run_number"] == 2
    assert (status["status"], status["processed_count"], status["total_tokens"]) == (
        "pending", 0, None,
    )  # fmt: skip
    assert status["classification"] is None
    assert get_json(client, "/documents/doc-1/tokens") == {
        "total": 0, "limit": 50, "offset": 0, "items": [],
    }  # fmt: skip
    assert rows(seeded, "select count(*) from tokens") == [(0,)]
    assert rows(seeded, JOBS) == [
        (1, "classification", "cancelled"), (1, "extraction", "succeeded"),
        (2, "extraction", "pending"),
    ]  # fmt: skip


def test_a_superseded_run_cannot_be_finished_by_a_late_worker(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    first = submit(client, "doc-1", LONGER)
    run_extraction(seeded, settings, first["run_id"])
    submit(client, "doc-1", OTHER)
    run_classification(seeded, settings, first["run_id"])
    assert rows(seeded, RUNS, d="doc-1") == [(1, "superseded"), (2, "pending")]
    assert rows(seeded, "select count(*) from tokens") == [(0,)]
    assert get_json(client, "/documents/doc-1/status")["processed_count"] == 0


def test_force_on_a_document_never_seen_is_simply_run_one(client: TestClient) -> None:
    posted = submit(client, "doc-1", EXAMPLE, force=True)
    assert (posted["run_number"], posted["status"]) == (1, "pending")


def test_force_while_classifying_starts_over_with_the_same_text(
    client: TestClient, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    first = submit(client, "doc-1", LONGER)
    run_extraction(seeded, settings, first["run_id"])
    forced = submit(client, "doc-1", LONGER, force=True)
    assert forced["run_number"] == 2 and forced["run_id"] != first["run_id"]
    assert rows(seeded, "select count(*) from tokens") == [(0,)]
    run_extraction(seeded, settings, forced["run_id"])
    run_classification(seeded, settings, forced["run_id"])
    final = get_json(client, "/documents/doc-1/status")
    assert final["status"] == "completed" and final["run_number"] == 2
    assert final["processed_count"] == final["total_tokens"] > 0


def test_run_numbers_count_up_and_only_the_latest_run_is_current(
    client: TestClient, seeded: SqlUnitOfWork
) -> None:
    texts = [EXAMPLE, OTHER, LONGER, "Fourth text."]
    posted = [submit(client, "doc-1", text) for text in texts]
    assert [item["run_number"] for item in posted] == [1, 2, 3, 4]
    assert len({item["run_id"] for item in posted}) == 4
    assert rows(seeded, RUNS, d="doc-1") == [
        (1, "superseded"), (2, "superseded"), (3, "superseded"), (4, "pending"),
    ]  # fmt: skip
    listed = get_json(client, "/documents")
    assert listed["total"] == 1 and listed["items"][0]["run_number"] == 4


def test_documents_are_independent_even_with_identical_text(
    client: TestClient, completed_doc: str, seeded: SqlUnitOfWork
) -> None:
    before = get_json(client, f"/documents/{completed_doc}/tokens", limit=500)
    other = submit(client, "doc-2", LONGER)
    assert (other["run_number"], other["status"]) == (1, "pending")
    submit(client, "doc-2", OTHER)
    assert get_json(client, f"/documents/{completed_doc}/tokens", limit=500) == before
    assert get_json(client, f"/documents/{completed_doc}/status")["status"] == "completed"


def test_document_ids_are_case_sensitive(client: TestClient) -> None:
    lower = submit(client, "report", EXAMPLE)
    upper = submit(client, "REPORT", EXAMPLE)
    assert lower["run_id"] != upper["run_id"] and upper["run_number"] == 1
    assert client.get("/documents/Report/status").status_code == 404
    assert get_json(client, "/documents")["total"] == 2


def test_the_same_text_after_a_failure_retries_the_same_run_and_keeps_finished_tokens(
    client: TestClient, auth_failed_doc: str, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    failed = get_json(client, f"/documents/{auth_failed_doc}/status")
    done_sql = "select id, classified_at from tokens where status = 'classified' order by id"
    done_before = rows(seeded, done_sql)
    assert failed["status"] == "failed" and 0 < len(done_before) < failed["total_tokens"]

    retried = submit(client, auth_failed_doc, LONGER)
    assert (retried["run_id"], retried["run_number"]) == (failed["run_id"], 1)
    assert retried["status"] == "classifying"
    status = get_json(client, f"/documents/{auth_failed_doc}/status")
    assert status["classification"]["status"] == "pending" and status["failed_count"] == 0
    assert status["extraction"]["attempts"] == 1, "extraction is not repeated"

    run_classification(seeded, settings, failed["run_id"])
    final = get_json(client, f"/documents/{auth_failed_doc}/status")
    assert final["status"] == "completed" and final["processed_count"] == final["total_tokens"]
    assert final["classification"]["last_error"] is None
    kept = {row[0]: row[1] for row in rows(seeded, done_sql)}
    assert all(kept[token_id] == when for token_id, when in done_before)


def test_new_text_after_a_failure_is_a_fresh_run_not_a_retry(
    client: TestClient, auth_failed_doc: str, seeded: SqlUnitOfWork
) -> None:
    second = submit(client, auth_failed_doc, OTHER)
    assert (second["run_number"], second["status"]) == (2, "pending")
    assert rows(seeded, RUNS, d=auth_failed_doc) == [(1, "superseded"), (2, "pending")]
    assert rows(seeded, "select count(*) from tokens") == [(0,)]


def test_a_failed_document_can_fail_again_and_still_be_retried(
    client: TestClient, auth_failed_doc: str, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    run_id = submit(client, auth_failed_doc, LONGER)["run_id"]
    with seeded.begin() as tx:
        job = next(j for j in tx.jobs.for_run(run_id) if j.stage is Stage.CLASSIFICATION)
    build_classification(settings, seeded, Unauthorised()).execute(job.id, "test-worker")
    assert get_json(client, f"/documents/{auth_failed_doc}/status")["status"] == "failed"
    assert submit(client, auth_failed_doc, LONGER)["status"] == "classifying"
    run_classification(seeded, settings, run_id)
    assert get_json(client, f"/documents/{auth_failed_doc}/status")["status"] == "completed"


def test_a_completed_document_posted_with_force_is_processed_from_scratch(
    client: TestClient, completed_doc: str, seeded: SqlUnitOfWork, settings: Settings
) -> None:
    old = get_json(client, f"/documents/{completed_doc}/tokens", limit=500)
    forced = submit(client, completed_doc, LONGER, force=True)
    assert (forced["run_number"], forced["status"]) == (2, "pending")
    run_extraction(seeded, settings, forced["run_id"])
    run_classification(seeded, settings, forced["run_id"])
    new = get_json(client, f"/documents/{completed_doc}/tokens", limit=500)

    def content(item: dict[str, object]) -> tuple[object, ...]:
        return (item["text"], item["char_start"], item["char_end"], item["classification"])

    assert [content(item) for item in new["items"]] == [content(item) for item in old["items"]]
    assert {item["id"] for item in new["items"]}.isdisjoint(item["id"] for item in old["items"])
