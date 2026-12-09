"""Check that annotation files can be placed in their documents.

    uv run python scripts/check_annotations.py data/heldout/documents data/heldout/annotations

For each document with an annotation file: every line must use a known label and must be
found in the document after the previous one. Prints one line per document.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from golden_offsets import locate, parse_annotation_file

LABELS = frozenset(
    {
        "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
        "PRODUCT", "DATE", "TIME", "MONEY", "PERCENT", "QUANTITY", "ORDINAL", "CARDINAL",
        "ADDRESS",
    }
)  # fmt: skip


def problems(document: Path, annotation: Path) -> list[str]:
    annotations = parse_annotation_file(annotation.read_text(encoding="utf-8"))
    found = [
        f"unknown label {label!r} on {item.text!r}"
        for item in annotations
        for label in (item.type, *item.alt_types)
        if label not in LABELS
    ]
    try:
        locate(document.read_text(encoding="utf-8"), annotations)
    except ValueError as error:
        found.append(str(error))
    return found or [f"ok, {len(annotations)} entities"]


def main() -> int:
    documents, annotations = Path(sys.argv[1]), Path(sys.argv[2])
    bad = 0
    for document in sorted(documents.glob("*.txt")):
        annotation = annotations / document.name
        result = problems(document, annotation) if annotation.exists() else ["no annotation"]
        bad += not result[0].startswith("ok")
        print(f"{document.stem}: {'; '.join(result)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
