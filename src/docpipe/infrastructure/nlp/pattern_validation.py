"""Check entity ruler patterns before they are stored, by building a real spaCy ruler."""

from collections.abc import Iterator, Sequence

from docpipe.domain.config_models import RulerPattern, Ruleset
from docpipe.infrastructure.nlp.spacy_extractor import build_ruler

MAX_PATTERNS = 2000
MAX_REGEX_CHARS = 200


class InvalidPattern(ValueError):
    pass


def regex_strings(value: object) -> Iterator[str]:
    """Every regular expression inside a token pattern, however deeply nested."""
    if isinstance(value, dict):
        for key, inner in value.items():
            if key == "REGEX" and isinstance(inner, str):
                yield inner
            else:
                yield from regex_strings(inner)
    elif isinstance(value, list):
        for item in value:
            yield from regex_strings(item)


def validate_patterns(patterns: Sequence[RulerPattern]) -> None:
    """Raise InvalidPattern unless spaCy accepts every pattern and the limits hold.

    The limits keep a ruleset cheap to run on every document: a long regular
    expression is the usual way to make matching slow.
    """
    if len(patterns) > MAX_PATTERNS:
        raise InvalidPattern(f"a ruleset may hold at most {MAX_PATTERNS} patterns")
    for position, item in enumerate(patterns):
        if isinstance(item.pattern, str) and len(item.pattern) > MAX_REGEX_CHARS:
            raise InvalidPattern(f"pattern {position}: phrase longer than {MAX_REGEX_CHARS}")
        if any(len(regex) > MAX_REGEX_CHARS for regex in regex_strings(item.pattern)):
            raise InvalidPattern(
                f"pattern {position}: regular expression longer than {MAX_REGEX_CHARS} characters"
            )
    try:
        build_ruler(Ruleset(version=1, patterns=list(patterns)))
    except Exception as error:
        detail = str(error).strip().splitlines()[0][:300]
        raise InvalidPattern(f"spaCy rejected the patterns: {detail}") from None
