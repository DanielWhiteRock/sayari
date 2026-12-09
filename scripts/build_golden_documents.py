"""Build seeds/golden_documents.json from data/golden.

    uv run python scripts/build_golden_documents.py

Inputs:
  data/golden/documents/<name>.txt       the documents
  data/golden/ground_truth.json          expected entities in five coarse types
  data/golden/annotations/<name>.txt     expected entities in the full label set

Per document it writes one extraction case (every expected entity with offsets) and one
classification case per distinct unambiguous entity. A classification case carries the type
the NLP stage really gives that span, so the LLM gets the hint it would get in production;
entities the NLP stage does not find are measured by the extraction case alone.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from docpipe.domain.config_models import Ruleset  # noqa: E402
from docpipe.domain.entities import DocumentPart  # noqa: E402
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor  # noqa: E402
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES  # noqa: E402
from golden_offsets import Annotation, Located, locate, parse_annotation_file  # noqa: E402

GOLDEN = ROOT / "data" / "golden"
COARSE_TYPES = ["PERSON", "ORG", "LOC", "DATE", "MONEY"]
# The ground truth's LOC entities are all cities, which the pipeline's label set calls GPE.
TO_CATEGORY = {"ORG": "COMPANY", "LOC": "GPE"}


def annotations_for(
    name: str,
    ground_truth: dict[str, list[dict[str, str]]],
    annotations_dir: Path = GOLDEN / "annotations",
) -> tuple[list[Annotation], bool]:
    """The expected entities of a document, and whether they use the coarse five types."""
    own = annotations_dir / f"{name}.txt"
    if own.exists():
        return parse_annotation_file(own.read_text(encoding="utf-8")), False
    return [Annotation(item["text"], item["type"]) for item in ground_truth[name]], True


def extraction_case(text: str, located: list[Located], coarse: bool) -> dict[str, object]:
    entities = []
    for item in located:
        entity: dict[str, object] = {
            "text": item.annotation.text,
            "type": item.annotation.type,
            "char_start": item.char_start,
            "char_end": item.char_end,
        }
        if item.annotation.alt_types:
            entity["alt_types"] = list(item.annotation.alt_types)
        if item.annotation.optional:
            entity["optional"] = True
        entities.append(entity)
    expected: dict[str, object] = {"entities": entities}
    if coarse:
        expected["annotated_types"] = COARSE_TYPES
    return {"dataset": "default", "target_stage": "extraction", "text": text, "expected": expected}


def paragraph_of(text: str, start: int, end: int) -> str:
    first = text.rfind("\n", 0, start) + 1
    last = text.find("\n", end)
    return text[first : len(text) if last < 0 else last].strip()


def classification_cases(
    text: str, located: list[Located], nlp_types: dict[tuple[int, int], str]
) -> list[dict[str, object]]:
    cases: dict[tuple[str, str, str], dict[str, object]] = {}
    for item in located:
        note = item.annotation
        nlp_type = nlp_types.get((item.char_start, item.char_end))
        if note.optional or note.alt_types or nlp_type is None:
            continue
        expected = TO_CATEGORY.get(note.type, note.type)
        paragraph = paragraph_of(text, item.char_start, item.char_end)
        cases.setdefault(
            (note.text, nlp_type, expected),
            {
                "dataset": "default",
                "target_stage": "classification",
                "text": paragraph,
                "expected": {
                    "token": note.text,
                    "nlp_entity_type": nlp_type,
                    "classification": expected,
                },
            },
        )
    return list(cases.values())


def main() -> None:
    ground_truth = json.loads((GOLDEN / "ground_truth.json").read_text(encoding="utf-8"))
    ruleset = Ruleset.model_validate(
        json.loads((ROOT / "seeds" / "entity_ruler_patterns.json").read_text(encoding="utf-8"))
    )
    extractor = SpacyExtractor(ruleset, SPACY_DEFAULT_TYPES)
    cases: list[dict[str, object]] = []
    for path in sorted((GOLDEN / "documents").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        annotations, coarse = annotations_for(path.stem, ground_truth)
        located = locate(text, annotations)
        part = DocumentPart(text=text, base_offset=0, first_page=1, first_sentence=1)
        nlp_types = {
            (item.char_start, item.char_end): item.nlp_entity_type
            for item in extractor.extract(part)
        }
        document_cases = [
            extraction_case(text, located, coarse),
            *classification_cases(text, located, nlp_types),
        ]
        cases.extend(document_cases)
        print(
            f"{path.stem}: {len(located)} entities, {len(document_cases) - 1} classification cases"
        )
    target = ROOT / "seeds" / "golden_documents.json"
    target.write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"wrote {len(cases)} cases to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
