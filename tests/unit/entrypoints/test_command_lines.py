"""Command-line contracts of the worker and evaluate commands: arguments and exit codes."""

import pytest

from docpipe.entrypoints.evaluate import main as evaluate_main
from docpipe.entrypoints.evaluate import parse as evaluate_parse
from docpipe.entrypoints.worker import main as worker_main

JOB = "00000000-0000-0000-0000-000000000001"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["extract"],
        ["extract", "--job-id"],
        ["extract", "--job-id", "not-a-uuid"],
        ["extract", "--job-id", ""],
        ["--job-id", JOB],
        ["summarise", "--job-id", JOB],
        ["EXTRACT", "--job-id", JOB],
        ["extract", "classify", "--job-id", JOB],
        ["extract", "--job-id", JOB, "--force"],
    ],
)
def test_the_worker_refuses_a_bad_command_line_with_exit_code_two(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        worker_main(argv)
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert "usage: worker" in captured.err and captured.out == ""


def test_the_worker_help_names_both_stages_and_the_exit_codes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        worker_main(["--help"])
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    assert "classify" in text and "extract" in text and "--job-id" in text
    assert "Exit code 0" in text


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--kind", "ruleset"],
        ["--version", "2"],
        ["--kind", "everything", "--version", "2"],
        ["--kind", "RULESET", "--version", "2"],
        ["--kind", "ruleset", "--version"],
        ["--kind", "ruleset", "--version", "2", "--activate", "yes"],
        ["--kind", "ruleset", "--version", "2", "--unknown"],
    ],
)
def test_evaluate_refuses_a_bad_command_line_before_touching_any_configuration(
    argv: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        evaluate_main(argv)
    assert exit_info.value.code == 2
    assert "usage: evaluate" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["prompt", "ruleset", "ladder"])
def test_evaluate_only_scores_unless_asked_to_activate_or_save(kind: str) -> None:
    plain = evaluate_parse(["--kind", kind, "--version", "classify_v1:3"])
    assert (plain.kind, plain.version) == (kind, "classify_v1:3")
    assert plain.activate is False and plain.save_baseline is False
    full = evaluate_parse(["--kind", kind, "--version", "3", "--activate", "--save-baseline"])
    assert full.activate is True and full.save_baseline is True
