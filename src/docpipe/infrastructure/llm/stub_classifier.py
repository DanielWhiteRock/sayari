"""A deterministic classifier for tests and offline demos. No network, optional delay."""

from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    LlmUsage,
    TokenClassification,
)
from docpipe.domain.ports import Sleeper
from docpipe.domain.tiers import tier0_category
from docpipe.infrastructure.llm.prompt_render import render_prompt

CONFIDENCE = 0.95
CHARS_PER_TOKEN = 4


class StubClassifier:
    """Labels each token from its NLP type, after waiting delay_ms like a slow model."""

    def __init__(self, delay_ms: int, sleeper: Sleeper) -> None:
        self._delay_ms = delay_ms
        self._sleeper = sleeper

    def classify(self, request: ClassificationRequest) -> ClassificationResponse:
        if self._delay_ms > 0:
            self._sleeper.sleep(self._delay_ms / 1000)
        prompt = render_prompt(request.prompt_template, request.tokens)
        results = [
            TokenClassification(
                token_id=token.token_id,
                classification=tier0_category(token.nlp_entity_type),
                confidence=CONFIDENCE,
                reasoning=f"Stub: NLP type {token.nlp_entity_type}.",
            )
            for token in request.tokens
        ]
        answer = {"results": [item.model_dump(mode="json") for item in results]}
        usage = LlmUsage(
            input_tokens=(len(prompt.system) + len(prompt.user)) // CHARS_PER_TOKEN,
            output_tokens=len(str(answer)) // CHARS_PER_TOKEN,
            latency_ms=self._delay_ms,
        )
        raw_request: dict[str, object] = {
            "model": request.model,
            "system": prompt.system,
            "user": prompt.user,
        }
        return ClassificationResponse(
            results=results, usage=usage, raw_request=raw_request, raw_response=dict(answer)
        )
