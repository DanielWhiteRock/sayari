"""Composition of the evaluation use case from settings."""

import anthropic

from docpipe.application.context import OffsetContextBuilder
from docpipe.application.evaluation.evaluate import EvaluateAndActivate
from docpipe.application.evaluation.judge import Judge, LlmJudge, StubJudge
from docpipe.domain.config_models import PromptVersion
from docpipe.domain.errors import InvalidConfig
from docpipe.domain.ports import Classifier, StructuredLlm
from docpipe.entrypoints.wiring import LLM_TIMEOUT_SECONDS, build_classifier
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.eval.files import FileReportStore, load_thresholds
from docpipe.infrastructure.llm.claude_cli_classifier import run_cli
from docpipe.infrastructure.llm.structured import AnthropicStructuredLlm, ClaudeCliStructuredLlm
from docpipe.infrastructure.nlp.spacy_extractor import SpacyExtractor
from docpipe.infrastructure.settings import Settings
from docpipe.infrastructure.system import SystemClock

THRESHOLDS_FILE = "eval_thresholds.json"


def report_store(settings: Settings) -> FileReportStore:
    return FileReportStore(settings.eval_reports_dir)


def structured_llm(settings: Settings) -> StructuredLlm:
    if settings.llm_provider == "claude_cli":
        return ClaudeCliStructuredLlm(run_cli, timeout_s=LLM_TIMEOUT_SECONDS)
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
    if not key:
        raise InvalidConfig("ANTHROPIC_API_KEY is not set (LLM_PROVIDER=anthropic)")
    return AnthropicStructuredLlm(
        anthropic.Anthropic(api_key=key, max_retries=2, timeout=LLM_TIMEOUT_SECONDS)
    )


def build_evaluation(settings: Settings, uow: SqlUnitOfWork) -> EvaluateAndActivate:
    def classifier() -> Classifier:
        try:
            return build_classifier(settings)
        except ValueError as error:
            raise InvalidConfig(str(error)) from None

    def judge(prompt: PromptVersion) -> Judge:
        if settings.llm_provider == "stub":
            return StubJudge()
        return LlmJudge(structured_llm(settings), prompt, settings.judge_model)

    return EvaluateAndActivate(
        uow=uow,
        extractor_for=lambda ruleset: SpacyExtractor(ruleset, settings.extracted_types),
        classifier_for=classifier,
        judge_for=judge,
        context=OffsetContextBuilder(max_sentence_chars=settings.context_max_chars),
        reports=report_store(settings),
        thresholds=load_thresholds(settings.seeds_dir / THRESHOLDS_FILE),
        provider=settings.llm_provider,
        clock=SystemClock(),
    )
