"""Run golden cases through a candidate configuration, without touching production tables."""

from collections.abc import Mapping, Sequence
from itertools import batched
from uuid import uuid4

from docpipe.application.evaluation.models import ClassificationOutcome
from docpipe.application.tiers import TokenOutcome, decide_token_outcome
from docpipe.domain.base import Frozen
from docpipe.domain.config_models import GoldenCase, Ladder, Tier
from docpipe.domain.entities import (
    ClassificationRequest,
    DocumentPart,
    ExtractedEntity,
    LlmUsage,
    TokenClassification,
    TokenToClassify,
)
from docpipe.domain.enums import Category
from docpipe.domain.errors import LlmError
from docpipe.domain.golden import ClassificationExpectation, classification_expectation
from docpipe.domain.ports import Classifier, ContextBuilder, Extractor

NO_USAGE = LlmUsage(input_tokens=0, output_tokens=0, latency_ms=0)


def add_usage(first: LlmUsage, second: LlmUsage | None) -> LlmUsage:
    if second is None:
        return first
    return LlmUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        latency_ms=first.latency_ms + second.latency_ms,
    )


class LadderRun(Frozen):
    outcomes: list[ClassificationOutcome]
    usage: LlmUsage
    calls: int
    failed_calls: int


def run_extraction_cases(
    cases: Sequence[GoldenCase], extractor: Extractor
) -> list[list[ExtractedEntity]]:
    """Each case's text as a one-part document, so offsets are those of the case."""
    return [
        extractor.extract(
            DocumentPart(text=case.text, base_offset=0, first_page=1, first_sentence=1)
        )
        for case in cases
    ]


class _Pending:
    """A golden token on its way up the ladder."""

    def __init__(self, case: GoldenCase) -> None:
        self.case = case
        self.expected: ClassificationExpectation = classification_expectation(case)
        self.token_id = uuid4()
        self.start = case.text.find(self.expected.token)
        self.token: TokenToClassify | None = None
        self.result: TokenClassification | None = None

    def ask(self, context: ContextBuilder, tier: Tier) -> TokenToClassify:
        end = self.start + len(self.expected.token)
        self.token = TokenToClassify(
            token_id=self.token_id,
            text=self.expected.token,
            nlp_entity_type=self.expected.nlp_entity_type,
            context=context.build(self.case.text, self.start, end, tier.context_scope),
        )
        return self.token

    def outcome(self, tier: int, accepted: bool) -> ClassificationOutcome:
        assert self.token is not None
        predicted = self.result.classification if accepted and self.result else Category.UNKNOWN
        return ClassificationOutcome(
            case=self.case,
            token=self.token,
            expected=self.expected.classification,
            result=self.result,
            predicted=predicted,
            tier=tier,
        )


class LadderRunner:
    """Climbs the ladder with the golden classification cases, as the worker does with tokens."""

    def __init__(self, classifier: Classifier, context: ContextBuilder) -> None:
        self._classifier = classifier
        self._context = context
        self._usage = NO_USAGE
        self._calls = 0
        self._failed = 0

    def run(
        self, cases: Sequence[GoldenCase], ladder: Ladder, templates: Mapping[int, str]
    ) -> LadderRun:
        waiting = [_Pending(case) for case in cases]
        done: dict[int, ClassificationOutcome] = {}
        for tier in ladder.tiers[1:]:
            climbing: list[_Pending] = []
            for batch in batched(waiting, tier.batch_size):
                self._ask(batch, tier, templates[tier.level])
                for item in batch:
                    decision = decide_token_outcome(item.result, tier.level, ladder)
                    if decision is TokenOutcome.ESCALATE:
                        climbing.append(item)
                    else:
                        accepted = decision is TokenOutcome.CLASSIFIED
                        done[id(item)] = item.outcome(tier.level, accepted)
            waiting = climbing
        outcomes = list(done.values())
        return LadderRun(
            outcomes=outcomes, usage=self._usage, calls=self._calls, failed_calls=self._failed
        )

    def _ask(self, batch: Sequence[_Pending], tier: Tier, template: str) -> None:
        """One call for the batch. A failed call leaves the tokens without an answer."""
        assert tier.model is not None
        tokens = [item.ask(self._context, tier) for item in batch]
        request = ClassificationRequest(model=tier.model, prompt_template=template, tokens=tokens)
        self._calls += 1
        for item in batch:
            item.result = None
        try:
            response = self._classifier.classify(request)
        except LlmError as error:
            self._failed += 1
            self._usage = add_usage(self._usage, error.usage)
            return
        self._usage = add_usage(self._usage, response.usage)
        answers = {result.token_id: result for result in response.results}
        for item in batch:
            item.result = answers.get(item.token_id)
