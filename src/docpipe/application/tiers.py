"""What happens to a token after a tier has answered."""

from enum import StrEnum

from docpipe.domain.config_models import Ladder
from docpipe.domain.entities import TokenClassification


class TokenOutcome(StrEnum):
    CLASSIFIED = "classified"
    ESCALATE = "escalate"
    NEEDS_REVIEW = "needs_review"


def decide_token_outcome(
    result: TokenClassification | None, tier: int, ladder: Ladder
) -> TokenOutcome:
    """Accept at or above the tier's threshold; otherwise climb, or give up at the top.

    A missing result means the model's answer was invalid or refused.
    """
    current = ladder.tier(tier)
    if current is None:
        return TokenOutcome.NEEDS_REVIEW
    if result is not None and result.confidence >= current.accept_threshold:
        return TokenOutcome.CLASSIFIED
    return TokenOutcome.ESCALATE if tier < ladder.top_level else TokenOutcome.NEEDS_REVIEW
