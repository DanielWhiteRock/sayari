"""Score the final tokens of a processed document against its golden entities.

Unlike the stage scorers this looks at what a client gets from the API: the
span the NLP stage found and the label the classification stage gave it.
"""

from collections.abc import Sequence

from docpipe.application.evaluation.scorers import CaseMatch, f1_of, ratio
from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase
from docpipe.domain.entities import ExtractedEntity
from docpipe.domain.enums import NlpConfidence

# Golden entities are written with spaCy's names; the pipeline's label for ORG is COMPANY.
AS_GOLDEN = {"COMPANY": "ORG"}
NO_LABEL = "UNKNOWN"
REJECTED = "NOT_ENTITY"  # the classifier decided the candidate is not an entity


class FinalToken(Frozen):
    """A token as GET /documents/{id}/tokens returns it."""

    text: str
    char_start: int
    char_end: int
    classification: str | None
    nlp_entity_type: str
    status: str
    tier: int


class DocumentScore(Frozen):
    document: str
    expected: int
    found_spans: int  # expected entities found with the exact span
    right_labels: int  # of those, how many also got an accepted label
    unexpected: int
    missed: int
    needs_review: int
    rejected: int = 0  # candidates the classifier decided are not entities
    errors: list[dict[str, object]]

    @property
    def span_f1(self) -> float:
        return f1_of(self.found_spans, self.unexpected, self.missed)[2]

    @property
    def label_accuracy(self) -> float:
        return ratio(self.right_labels, self.found_spans, empty=1.0)

    @property
    def strict_f1(self) -> float:
        """Right span and right label. A wrong label is both a miss and a false find."""
        wrong = self.found_spans - self.right_labels
        return f1_of(self.right_labels, self.unexpected + wrong, self.missed + wrong)[2]


def _as_entity(token: FinalToken) -> ExtractedEntity:
    label = token.classification or NO_LABEL
    return ExtractedEntity(
        text=token.text,
        nlp_entity_type=AS_GOLDEN.get(label, label),
        char_start=token.char_start,
        char_end=token.char_end,
        page_number=1,
        sentence_number=1,
        nlp_confidence=NlpConfidence.LOW,
    )


def score_document(name: str, case: GoldenCase, tokens: Sequence[FinalToken]) -> DocumentScore:
    """Compare one document's final tokens with its golden extraction case."""
    kept = [token for token in tokens if token.classification != REJECTED]
    match = CaseMatch(case, [_as_entity(token) for token in kept])
    errors: list[dict[str, object]] = []
    right = 0
    for target, entity in match.hits:
        if match.type_agrees(target, entity):
            right += 1
        else:
            errors.append(
                {
                    "kind": "wrong_label",
                    "text": target.text,
                    "expected": target.type,
                    "got": entity.nlp_entity_type,
                    "at": target.char_start,
                }
            )
    errors += [
        {"kind": "unexpected", "text": e.text, "got": e.nlp_entity_type, "at": e.char_start}
        for e in match.extra
    ]
    errors += [
        {"kind": "missed", "text": e.text, "expected": e.type, "at": e.char_start}
        for e in match.missed
    ]
    return DocumentScore(
        document=name,
        expected=len(match.hits) + len(match.missed),
        found_spans=len(match.hits),
        right_labels=right,
        unexpected=len(match.extra),
        missed=len(match.missed),
        needs_review=sum(token.status == "needs_review" for token in tokens),
        rejected=len(tokens) - len(kept),
        errors=errors,
    )


def total(scores: Sequence[DocumentScore]) -> DocumentScore:
    return DocumentScore(
        document="TOTAL",
        expected=sum(item.expected for item in scores),
        found_spans=sum(item.found_spans for item in scores),
        right_labels=sum(item.right_labels for item in scores),
        unexpected=sum(item.unexpected for item in scores),
        missed=sum(item.missed for item in scores),
        needs_review=sum(item.needs_review for item in scores),
        rejected=sum(item.rejected for item in scores),
        errors=[],
    )
