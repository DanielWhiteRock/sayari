"""Every process logs JSON lines to standard output and to its own file in the log folder.

Lines from structlog (entrypoints, infrastructure) and from the standard library's logging
(application code, which may not import structlog) come out in one format, with the ids
bound to the context on every line.
"""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog

from docpipe.infrastructure.logging import bind_context, configure_logging, get_logger


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in root.handlers:
        handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.contextvars.clear_contextvars()
    structlog.reset_defaults()


def lines_of(path: Path) -> list[dict[str, object]]:
    for handler in logging.getLogger().handlers:
        handler.flush()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_structlog_and_stdlib_lines_reach_the_file_as_json(tmp_path: Path) -> None:
    configure_logging("api", tmp_path)
    bind_context(document_id="doc-1", stage="extraction")
    get_logger().info("from structlog", tokens=3)
    logging.getLogger("docpipe.application.example").info("from stdlib", extra={"calls": 2})

    lines = lines_of(tmp_path / "api.log")
    by_event = {line["event"]: line for line in lines}
    assert by_event["from structlog"]["tokens"] == 3
    assert by_event["from stdlib"]["calls"] == 2
    for line in by_event.values():
        assert line["level"] == "info"
        assert line["document_id"] == "doc-1" and line["stage"] == "extraction"
        assert str(line["timestamp"]).endswith("Z")


def test_lines_also_go_to_standard_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging("worker", tmp_path)
    logging.getLogger("docpipe.x").warning("lease lost")
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert any(line["event"] == "lease lost" and line["level"] == "warning" for line in printed)


def test_critical_is_kept_as_its_own_level(tmp_path: Path) -> None:
    configure_logging("orchestrator", tmp_path)
    logging.getLogger("docpipe.x").critical("job failed", extra={"attempts": 5})
    get_logger().critical("database unavailable")
    levels = {line["event"]: line["level"] for line in lines_of(tmp_path / "orchestrator.log")}
    assert levels == {"job failed": "critical", "database unavailable": "critical"}


def test_debug_lines_are_left_out_at_the_default_level(tmp_path: Path) -> None:
    configure_logging("api", tmp_path)
    logging.getLogger("docpipe.x").debug("noise")
    get_logger().debug("more noise")
    assert lines_of(tmp_path / "api.log") == []


def test_an_unwritable_log_dir_falls_back_to_standard_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("x")
    configure_logging("api", not_a_folder)
    get_logger().info("still logged")
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    events = {line["event"] for line in printed}
    assert "still logged" in events and "log file not available" in events


def test_without_a_log_dir_only_standard_output_is_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging("api", None)
    get_logger().info("stdout only")
    assert "stdout only" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_configuring_twice_does_not_duplicate_lines(tmp_path: Path) -> None:
    configure_logging("api", tmp_path)
    configure_logging("api", tmp_path)
    get_logger().info("once")
    assert [line["event"] for line in lines_of(tmp_path / "api.log")] == ["once"]
