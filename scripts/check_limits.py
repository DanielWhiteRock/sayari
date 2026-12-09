"""Guard rails: no Python file over the line limit, and enough tests by line count."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def count_lines(path: Path) -> int:
    """Number of lines in a file."""
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def python_files(root: Path) -> list[Path]:
    """Every Python file under a directory, in a stable order."""
    return sorted(root.rglob("*.py"))


def oversized(root: Path, limit: int = 400) -> list[Path]:
    """Python files under root that are longer than the limit."""
    return [path for path in python_files(root) if count_lines(path) > limit]


def total_lines(root: Path) -> int:
    """Total line count of all Python files under a directory."""
    return sum(count_lines(path) for path in python_files(root))


def ratio_of_tests(src: Path, tests: Path) -> float:
    """Share of all Python lines that are test lines (0.0 for an empty project)."""
    test_lines = total_lines(tests)
    all_lines = test_lines + total_lines(src)
    return test_lines / all_lines if all_lines else 0.0


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("src"))
    parser.add_argument("--tests", type=Path, default=Path("tests"))
    parser.add_argument("--max-lines", type=int, default=400)
    parser.add_argument("--min-test-ratio", type=float, default=0.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Return 0 when every limit holds, 1 otherwise."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    too_long = oversized(args.src, args.max_lines) + oversized(args.tests, args.max_lines)
    for path in too_long:
        print(f"FAIL {path}: {count_lines(path)} lines (limit {args.max_lines})")
    ratio = ratio_of_tests(args.src, args.tests)
    ratio_ok = ratio >= args.min_test_ratio
    status = "ok" if ratio_ok else "FAIL"
    print(f"{status} test ratio {ratio:.2f} (minimum {args.min_test_ratio:.2f})")
    return 0 if ratio_ok and not too_long else 1


if __name__ == "__main__":
    raise SystemExit(main())
