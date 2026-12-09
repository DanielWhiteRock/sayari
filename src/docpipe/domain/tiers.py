"""Rule-side tier logic: where a token starts and what tier 0 labels it."""

from docpipe.domain.enums import Category, NlpConfidence

START_TIERS: dict[NlpConfidence, int] = {
    NlpConfidence.HIGH: 0,
    NlpConfidence.LOW: 1,
    NlpConfidence.REVIEW: 2,
}


def start_tier(band: NlpConfidence) -> int:
    """High is labelled by rule, low starts with the cheapest LLM tier, review with more context."""
    return START_TIERS[band]


def tier0_category(nlp_entity_type: str) -> Category:
    """The category a rule-certain entity gets without an LLM: its own type, ORG as COMPANY."""
    if nlp_entity_type == "ORG":
        return Category.COMPANY
    if nlp_entity_type in Category.__members__:
        return Category[nlp_entity_type]
    return Category.UNKNOWN
