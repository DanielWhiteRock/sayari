"""Where a token starts on the escalation ladder."""

from docpipe.domain.enums import NlpConfidence

START_TIERS: dict[NlpConfidence, int] = {
    NlpConfidence.HIGH: 0,
    NlpConfidence.LOW: 1,
    NlpConfidence.REVIEW: 2,
}


def start_tier(band: NlpConfidence) -> int:
    """High is labelled by rule, low starts with the cheapest LLM tier, review with more context."""
    return START_TIERS[band]
