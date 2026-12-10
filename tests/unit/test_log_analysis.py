"""Reading the JSON log files back: what happened, what was critical, how long stages took."""

import csv
import json
from pathlib import Path

import pytest

from analyse_logs import main
from docpipe.infrastructure.log_analysis import analyse, analyse_folder

RUN = "4a7c0f3e-0000-4000-8000-000000000001"


def line(event: str, level: str = "info", **fields: object) -> str:
    return json.dumps(
        {"event": event, "level": level, "timestamp": "2026-12-10T10:00:00Z", **fields}
    )


LINES = [
    line("request accepted", run_id=RUN, document_id="doc-1"),
    line("extraction finished", run_id=RUN, tokens=12, ms=40),
    line("extraction finished", run_id=RUN, tokens=3, ms=10),
    line("classification batch", run_id=RUN, tier=1, ms=900),
    line("llm retry", "warning", outcome="rate_limited"),
    line("job failed", "critical", run_id=RUN, stage="classification", reason="attempts used up"),
    "Traceback (most recent call last):",
    "",
]


def test_lines_are_counted_by_level_and_event() -> None:
    summary = analyse("worker", LINES)
    assert summary.lines == 7 and summary.unparsed == 1
    assert summary.by_level == {"info": 4, "warning": 1, "critical": 1}
    counts = {(row.process, row.event, row.level): row.count for row in summary.events}
    assert counts[("worker", "extraction finished", "info")] == 2
    assert counts[("worker", "job failed", "critical")] == 1


def test_criticals_keep_their_ids_and_reason() -> None:
    [critical] = analyse("worker", LINES).criticals
    assert (critical.process, critical.event, critical.run_id) == ("worker", "job failed", RUN)
    assert critical.detail == "stage=classification reason=attempts used up"


def test_durations_are_summarised_per_event() -> None:
    timings = {row.event: row for row in analyse("worker", LINES).timings}
    assert (timings["extraction finished"].count, timings["extraction finished"].max_ms) == (2, 40)
    assert timings["extraction finished"].median_ms == 25
    assert timings["classification batch"].median_ms == 900


def test_a_folder_is_read_file_by_file_named_by_process(tmp_path: Path) -> None:
    (tmp_path / "api.log").write_text(line("request accepted") + "\n")
    (tmp_path / "worker.log").write_text("\n".join(LINES) + "\n")
    (tmp_path / "notes.txt").write_text("not a log")
    summary = analyse_folder(tmp_path)
    assert {row.process for row in summary.events} == {"api", "worker"}
    assert summary.lines == 8


def write_logs(folder: Path, *lines: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "worker.log").write_text("\n".join(lines) + "\n")
    return folder


def test_the_script_writes_the_csv_files(tmp_path: Path) -> None:
    logs = write_logs(tmp_path / "logs", *LINES)
    out = tmp_path / "out"
    assert main(["--log-dir", str(logs), "--out", str(out)]) == 0
    with (out / "criticals.csv").open() as handle:
        assert [row["event"] for row in csv.DictReader(handle)] == ["job failed"]
    assert {path.name for path in out.iterdir()} == {
        "events.csv", "criticals.csv", "timings.csv", "levels.csv",
    }  # fmt: skip


@pytest.mark.parametrize(("critical", "code"), [(True, 1), (False, 0)])
def test_check_fails_only_when_something_was_critical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], critical: bool, code: int
) -> None:
    lines = [line("request accepted")] + ([line("database unavailable", "critical")] * critical)
    logs = write_logs(tmp_path / "logs", *lines)
    assert main(["--log-dir", str(logs), "--check"]) == code
    printed = capsys.readouterr().out
    assert ("database unavailable" in printed) is critical


def test_a_missing_folder_is_an_error_not_a_pass(tmp_path: Path) -> None:
    assert main(["--log-dir", str(tmp_path / "none"), "--check"]) == 2
