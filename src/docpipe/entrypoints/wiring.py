"""Composition root: build the use cases from settings. The only place adapters are chosen."""

import os
import socket

import anthropic

from docpipe.application.classification import RunClassification
from docpipe.application.context import OffsetContextBuilder
from docpipe.application.extraction import RunExtraction
from docpipe.application.splitting import BoundarySplitter
from docpipe.domain.ports import Classifier
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier
from docpipe.infrastructure.llm.claude_cli_classifier import ClaudeCliClassifier, run_cli
from docpipe.infrastructure.llm.stub_classifier import StubClassifier
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.settings import Settings
from docpipe.infrastructure.system import RealSleeper, SystemClock

LLM_TIMEOUT_SECONDS = 120.0


def owner_id() -> str:
    """Identifies this worker process in a job's lease."""
    return f"{socket.gethostname()}:{os.getpid()}"


def build_classifier(settings: Settings) -> Classifier:
    """The classifier named by LLM_PROVIDER. Raises ValueError if it cannot be built."""
    if settings.llm_provider == "stub":
        return StubClassifier(settings.stub_delay_ms, RealSleeper())
    if settings.llm_provider == "claude_cli":
        return ClaudeCliClassifier(run_cli, timeout_s=LLM_TIMEOUT_SECONDS)
    if settings.llm_provider == "anthropic":
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is not set (LLM_PROVIDER=anthropic)")
        # Retries are done by the application's own budget, so the SDK does none.
        client = anthropic.Anthropic(api_key=key, max_retries=0, timeout=LLM_TIMEOUT_SECONDS)
        return AnthropicClassifier(client)
    raise ValueError(f"unknown LLM_PROVIDER: {settings.llm_provider}")


def build_extraction(settings: Settings, uow: SqlUnitOfWork) -> RunExtraction:
    return RunExtraction(
        uow=uow,
        splitter=BoundarySplitter(settings.part_max_chars),
        extractor_for=lambda ruleset: SpacyExtractor(ruleset, settings.extracted_types),
        clock=SystemClock(),
        lease_seconds=settings.lease_seconds,
        max_attempts=settings.job_max_attempts,
    )


def build_classification(
    settings: Settings, uow: SqlUnitOfWork, classifier: Classifier
) -> RunClassification:
    return RunClassification(
        uow=uow,
        classifier=classifier,
        provider=settings.llm_provider,
        context=OffsetContextBuilder(max_sentence_chars=settings.context_max_chars),
        clock=SystemClock(),
        sleeper=RealSleeper(),
        lease_seconds=settings.lease_seconds,
        max_attempts=settings.job_max_attempts,
        retry_budget=settings.llm_retry_budget,
    )
