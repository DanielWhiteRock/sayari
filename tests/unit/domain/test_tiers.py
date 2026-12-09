"""Where a token starts on the escalation ladder."""

import pytest

from docpipe.domain.enums import NlpConfidence
from docpipe.domain.tiers import start_tier


@pytest.mark.parametrize(
    ("band", "tier"),
    [(NlpConfidence.HIGH, 0), (NlpConfidence.LOW, 1), (NlpConfidence.REVIEW, 2)],
)
def test_start_tier_follows_the_band(band: NlpConfidence, tier: int) -> None:
    assert start_tier(band) == tier


def test_every_band_has_a_start_tier() -> None:
    assert all(start_tier(band) in (0, 1, 2) for band in NlpConfidence)
