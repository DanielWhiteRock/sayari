"""Pure helpers for one classification batch: the request, the rule label, the call rows."""

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from docpipe.application.llm_retry import AttemptRecord
from docpipe.domain.config_models import Tier
from docpipe.domain.entities import ClassificationRequest, TokenClassification, TokenToClassify
from docpipe.domain.ports import ContextBuilder
from docpipe.domain.records import NewLlmCall, TokenRecord
from docpipe.domain.tiers import tier0_category

RULE_REASONING = "Matched entity ruler pattern."


def rule_label(token: TokenRecord) -> TokenClassification:
    """Tier 0: a rule-certain token takes the category of its NLP type. No LLM."""
    return TokenClassification(
        token_id=token.id,
        classification=tier0_category(token.nlp_entity_type),
        confidence=1.0,
        reasoning=RULE_REASONING,
    )


def build_request(
    tokens: Sequence[TokenRecord],
    tier: Tier,
    model: str,
    template: str,
    source_text: str,
    context: ContextBuilder,
) -> ClassificationRequest:
    """Each token with as much surrounding text as the tier's scope allows."""
    items = [
        TokenToClassify(
            token_id=token.id,
            text=token.text,
            nlp_entity_type=token.nlp_entity_type,
            context=context.build(
                source_text, token.char_start, token.char_end, tier.context_scope
            ),
        )
        for token in tokens
    ]
    return ClassificationRequest(model=model, prompt_template=template, tokens=items)


def call_row(
    attempt: AttemptRecord, job_id: UUID, tier: int, provider: str, model: str, prompt_id: UUID,
    now: datetime,
) -> NewLlmCall:  # fmt: skip
    usage = attempt.usage
    return NewLlmCall(
        job_id=job_id,
        tier=tier,
        provider=provider,
        model=model,
        prompt_id=prompt_id,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
        latency_ms=usage.latency_ms if usage else 0,
        outcome=attempt.outcome,
        error=attempt.error,
        created_at=now,
    )


def trace_of(
    attempt: AttemptRecord, request: ClassificationRequest
) -> tuple[dict[str, object], dict[str, object]]:
    """The stored request and response; a try that sent nothing still names its tokens."""
    fallback: dict[str, object] = {
        "model": request.model,
        "token_ids": [str(token.token_id) for token in request.tokens],
    }
    return attempt.raw_request or fallback, attempt.raw_response or {"error": attempt.error}
