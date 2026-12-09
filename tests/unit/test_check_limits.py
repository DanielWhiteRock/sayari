"""Guard-rail script: file length limit and test-to-code ratio."""

from pathlib import Path

import pytest

from check_limits import count_lines, main, oversized, ratio_of_tests


def test_count_lines_counts_every_line(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("a = 1\n\nb = 2\n")
    assert count_lines(target) == 3


def test_oversized_flags_401_line_file(tmp_path: Path) -> None:
    (tmp_path / "big.py").write_text("x = 1\n" * 401)
    (tmp_path / "ok.py").write_text("x = 1\n" * 400)
    assert oversized(tmp_path) == [tmp_path / "big.py"]


def test_oversized_ignores_non_python_files(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x\n" * 900)
    assert oversized(tmp_path) == []


def test_oversized_looks_in_subdirectories(tmp_path: Path) -> None:
    nested = tmp_path / "pkg" / "sub"
    nested.mkdir(parents=True)
    (nested / "big.py").write_text("x = 1\n" * 500)
    assert oversized(tmp_path, limit=400) == [nested / "big.py"]


def test_ratio_is_tests_over_total(tmp_path: Path) -> None:
    src, tests = tmp_path / "src", tmp_path / "tests"
    src.mkdir()
    tests.mkdir()
    (src / "a.py").write_text("x\n" * 30)
    (tests / "t.py").write_text("x\n" * 70)
    assert ratio_of_tests(src, tests) == pytest.approx(0.70)


def test_ratio_of_empty_project_is_zero(tmp_path: Path) -> None:
    src, tests = tmp_path / "src", tmp_path / "tests"
    src.mkdir()
    tests.mkdir()
    assert ratio_of_tests(src, tests) == 0.0


def _project(tmp_path: Path, src_lines: int, test_lines: int) -> tuple[Path, Path]:
    src, tests = tmp_path / "src", tmp_path / "tests"
    src.mkdir()
    tests.mkdir()
    (src / "a.py").write_text("x\n" * src_lines)
    (tests / "t.py").write_text("x\n" * test_lines)
    return src, tests


def test_cli_passes_when_limits_hold(tmp_path: Path) -> None:
    src, tests = _project(tmp_path, 30, 70)
    args = ["--src", str(src), "--tests", str(tests), "--min-test-ratio", "0.7"]
    assert main(args) == 0


def test_cli_fails_below_ratio(tmp_path: Path) -> None:
    src, tests = _project(tmp_path, 30, 70)
    args = ["--src", str(src), "--tests", str(tests), "--min-test-ratio", "0.9"]
    assert main(args) == 1


def test_cli_fails_on_oversized_file(tmp_path: Path) -> None:
    src, tests = _project(tmp_path, 401, 2000)
    assert main(["--src", str(src), "--tests", str(tests)]) == 1


def test_cli_checks_test_files_for_length_too(tmp_path: Path) -> None:
    src, tests = _project(tmp_path, 10, 401)
    assert main(["--src", str(src), "--tests", str(tests)]) == 1


def test_cli_respects_custom_max_lines(tmp_path: Path) -> None:
    src, tests = _project(tmp_path, 50, 200)
    args = ["--src", str(src), "--tests", str(tests), "--max-lines", "40"]
    assert main(args) == 1
