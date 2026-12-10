"""Turn the held-out documents and their blind annotations into extraction cases.

    python scripts/build_heldout_cases.py

Writes data/heldout/extraction_cases.json: one golden-format extraction case per document.
The held-out set is never used to tune rules case by case; this file lets the test suite
measure extraction on it without an LLM.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_golden_documents import annotations_for, extraction_case  # noqa: E402
from golden_offsets import locate  # noqa: E402

HELDOUT = ROOT / "data" / "heldout"


def main() -> None:
    cases = []
    for path in sorted((HELDOUT / "documents").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        annotations, coarse = annotations_for(path.stem, {}, HELDOUT / "annotations")
        case = extraction_case(text, locate(text, annotations), coarse)
        cases.append({"document": path.stem, **case})
    out = HELDOUT / "extraction_cases.json"
    out.write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
