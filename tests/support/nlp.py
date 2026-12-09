"""Helpers for extractor tests: the seeded ruleset and document parts."""

import json
from functools import cache
from pathlib import Path

from docpipe.domain.config_models import Ruleset
from docpipe.domain.entities import DocumentPart
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.settings import SPACY_DEFAULT_TYPES

SEEDS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "seeds"


def seed_ruleset() -> Ruleset:
    data = json.loads((SEEDS / "entity_ruler_patterns.json").read_text())
    return Ruleset.model_validate(data)


@cache
def seeded_spacy_extractor() -> SpacyExtractor:
    return SpacyExtractor(seed_ruleset(), SPACY_DEFAULT_TYPES)


def part(text: str, base: int = 0, page: int = 1, sentence: int = 1) -> DocumentPart:
    return DocumentPart(text=text, base_offset=base, first_page=page, first_sentence=sentence)
