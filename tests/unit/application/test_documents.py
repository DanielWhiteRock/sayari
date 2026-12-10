"""Listing documents and reading the text of a document's current run."""

import pytest

from docpipe.application.documents import GetDocumentText, ListDocuments
from docpipe.domain.enums import RunStatus
from docpipe.domain.errors import DocumentNotFound
from tests.support.classification import SpyClassifier
from tests.unit.application.conftest import HIGH, LOW, World

TEXT = "John Smith works at Acme Corp."
PHRASES = {"John Smith": ("PERSON", LOW), "Acme Corp": ("ORG", HIGH)}


def test_an_empty_pipeline_lists_nothing(world: World) -> None:
    listing = ListDocuments(world.uow).execute(limit=10, offset=0)
    assert (listing.total, listing.items, listing.limit, listing.offset) == (0, [], 10, 0)


def test_a_summary_carries_the_runs_state_and_progress(world: World) -> None:
    job = world.extracted(TEXT, PHRASES)
    world.clock.advance(9)
    world.classification(SpyClassifier()).execute(job.id, "w1")
    (summary,) = ListDocuments(world.uow).execute(limit=10, offset=0).items
    run = world.run()
    assert (summary.document_id, summary.run_number, summary.status) == (
        "doc-1",
        1,
        RunStatus.COMPLETED,
    )
    assert (summary.size_bytes, summary.total_tokens) == (len(TEXT), 2)
    assert (summary.processed_count, summary.failed_count) == (2, 0)
    assert (summary.created_at, summary.completed_at) == (run.created_at, world.clock.now())


def test_a_run_still_waiting_has_no_total_and_no_completion_time(world: World) -> None:
    world.submit(TEXT)
    (summary,) = ListDocuments(world.uow).execute(limit=10, offset=0).items
    assert (summary.status, summary.total_tokens, summary.completed_at) == (
        RunStatus.PENDING,
        None,
        None,
    )


def test_a_page_is_a_slice_and_the_total_counts_every_document(world: World) -> None:
    for name in ("a", "b", "c", "d", "e"):
        world.submit(TEXT, name)
    listing = ListDocuments(world.uow).execute(limit=2, offset=3)
    assert [item.document_id for item in listing.items] == ["d", "e"]
    assert (listing.total, listing.limit, listing.offset) == (5, 2, 3)


def test_a_page_past_the_end_is_empty_but_still_reports_the_total(world: World) -> None:
    world.submit(TEXT)
    listing = ListDocuments(world.uow).execute(limit=10, offset=10)
    assert (listing.items, listing.total) == ([], 1)


def test_a_rerun_document_is_listed_once_with_its_current_run(world: World) -> None:
    world.submit(TEXT)
    world.submit("Changed text, longer than before.")
    listing = ListDocuments(world.uow).execute(limit=10, offset=0)
    assert listing.total == 1
    (summary,) = listing.items
    assert (summary.run_number, summary.status) == (2, RunStatus.PENDING)
    assert summary.size_bytes == len("Changed text, longer than before.")


def test_the_text_of_a_document_is_returned_exactly_as_submitted(world: World) -> None:
    text = "  Zoë met José 🎉\r\n\fPage two.\n"
    world.submit(text)
    found = GetDocumentText(world.uow).execute("doc-1")
    assert (found.document_id, found.run_number, found.text) == ("doc-1", 1, text)


def test_after_a_rerun_the_text_is_that_of_the_new_run(world: World) -> None:
    world.submit(TEXT)
    world.submit("Second version.")
    found = GetDocumentText(world.uow).execute("doc-1")
    assert (found.run_number, found.text) == (2, "Second version.")


def test_each_document_returns_its_own_text(world: World) -> None:
    world.submit("First document.", "doc-1")
    world.submit("Second document.", "doc-2")
    assert GetDocumentText(world.uow).execute("doc-1").text == "First document."
    assert GetDocumentText(world.uow).execute("doc-2").text == "Second document."


def test_the_text_of_an_unknown_document_is_an_error_naming_it(world: World) -> None:
    with pytest.raises(DocumentNotFound, match="'missing'"):
        GetDocumentText(world.uow).execute("missing")
