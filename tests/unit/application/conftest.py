"""A seeded in-memory pipeline for use-case tests: storage, clock, and the stages wired to them."""

import re
from collections.abc import Mapping
from uuid import uuid4

import pytest

from docpipe.application.classification import RunClassification
from docpipe.application.context import OffsetContextBuilder
from docpipe.application.extraction import RunExtraction
from docpipe.application.splitting import BoundarySplitter
from docpipe.application.submission import SubmitDocument, SubmitResult
from docpipe.domain.config_models import Ladder, NewTier, RulerPattern, Ruleset
from docpipe.domain.entities import DocumentPart, ExtractedEntity
from docpipe.domain.enums import ConfigStatus, ContextScope, NlpConfidence, PromptKind, Stage
from docpipe.domain.ports import Classifier, Extractor
from docpipe.domain.records import JobRecord, RunRecord, TokenRecord
from tests.support.app_extra import MemoryUnitOfWork
from tests.support.app_state import State
from tests.support.fakes import FakeClock, RecordingSleeper

LEASE, MAX_ATTEMPTS, RETRY_BUDGET = 15, 3, 3
SCOPES = [ContextScope.SENTENCE, ContextScope.PARAGRAPH, ContextScope.SECTION]
Phrases = Mapping[str, tuple[str, NlpConfidence]]
HIGH, LOW, REVIEW = NlpConfidence.HIGH, NlpConfidence.LOW, NlpConfidence.REVIEW


class PhraseExtractor:
    """Reports every occurrence of the given phrases, each with its type and band."""

    def __init__(self, phrases: Phrases) -> None:
        self._phrases = phrases
        self.parts: list[DocumentPart] = []

    def extract(self, part: DocumentPart) -> list[ExtractedEntity]:
        self.parts.append(part)
        found = [
            ExtractedEntity(
                text=phrase,
                nlp_entity_type=label,
                nlp_confidence=band,
                char_start=part.base_offset + match.start(),
                char_end=part.base_offset + match.end(),
                page_number=part.first_page,
                sentence_number=part.first_sentence,
            )
            for phrase, (label, band) in self._phrases.items()
            for match in re.finditer(re.escape(phrase), part.text)
        ]
        return sorted(found, key=lambda entity: entity.char_start)


class World:
    """One pipeline in memory, with the configuration the seeds would activate."""

    def __init__(self) -> None:
        self.uow = MemoryUnitOfWork()
        self.clock = FakeClock()
        self.sleeper = RecordingSleeper()
        with self.uow.begin() as tx:
            prompt = tx.config.create_prompt_draft(
                "classify_v1", PromptKind.CLASSIFICATION, "Classify.", "seed"
            )
            tx.config.activate_prompt(prompt.id)
        self.prompt_id = prompt.id
        acme = RulerPattern(id=uuid4(), label="ORG", pattern="Acme Corp", confidence=HIGH)
        self.state.rulesets[1] = Ruleset(version=1, patterns=[acme])
        self.state.ruleset_status[1] = ConfigStatus.ACTIVE
        self.use_ladder()

    @property
    def state(self) -> State:
        return self.uow.state

    def use_ladder(
        self, batch_size: int = 10, thresholds: tuple[float, ...] = (0.8, 0.8, 0.7)
    ) -> Ladder:
        """Activate a ladder: rules at tier 0, then one LLM tier per threshold."""
        tiers = [
            NewTier(
                level=0,
                model=None,
                prompt_id=None,
                context_scope=ContextScope.NONE,
                accept_threshold=1.0,
                batch_size=50,
            )
        ]
        for level, threshold in enumerate(thresholds, start=1):
            tiers.append(
                NewTier(
                    level=level,
                    model=f"model-{level}",
                    prompt_id=self.prompt_id,
                    context_scope=SCOPES[level - 1],
                    accept_threshold=threshold,
                    batch_size=batch_size,
                )
            )
        with self.uow.begin() as tx:
            ladder = tx.config.create_ladder_draft(tiers, "seed")
            tx.config.activate_ladder(ladder.version)
        return ladder

    def submit(self, text: str, document_id: str = "doc-1", force: bool = False) -> SubmitResult:
        return SubmitDocument(self.uow, self.clock).execute(document_id, text, force)

    def run(self, document_id: str = "doc-1") -> RunRecord:
        """The document's current run, as stored now."""
        current = self.state.documents[document_id].current_run_id
        assert current is not None
        return self.state.runs[current]

    def job(self, stage: Stage, document_id: str = "doc-1") -> JobRecord:
        run_id = self.run(document_id).id
        return next(j for j in self.state.jobs.values() if (j.run_id, j.stage) == (run_id, stage))

    def tokens(self, document_id: str = "doc-1") -> list[TokenRecord]:
        """The current run's tokens in document order."""
        run_id = self.run(document_id).id
        found = [token for token in self.state.tokens.values() if token.run_id == run_id]
        return sorted(found, key=lambda token: token.char_start)

    def extraction(self, extractor: Extractor, max_chars: int = 100_000) -> RunExtraction:
        splitter = BoundarySplitter(max_chars)
        return RunExtraction(
            self.uow, splitter, lambda _: extractor, self.clock, LEASE, MAX_ATTEMPTS
        )

    def extracted(self, text: str, phrases: Phrases, document_id: str = "doc-1") -> JobRecord:
        """Submit and extract a document; returns its pending classification job."""
        self.submit(text, document_id)
        job = self.job(Stage.EXTRACTION, document_id)
        self.extraction(PhraseExtractor(phrases)).execute(job.id, "extractor")
        return self.job(Stage.CLASSIFICATION, document_id)

    def classification(self, classifier: Classifier) -> RunClassification:
        return RunClassification(
            uow=self.uow,
            classifier=classifier,
            provider="spy",
            context=OffsetContextBuilder(max_sentence_chars=500),
            clock=self.clock,
            sleeper=self.sleeper,
            lease_seconds=LEASE,
            max_attempts=MAX_ATTEMPTS,
            retry_budget=RETRY_BUDGET,
        )


@pytest.fixture
def world() -> World:
    return World()
