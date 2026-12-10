"""Ports: what the application needs from the outside world."""

from collections.abc import Mapping
from datetime import datetime
from typing import Protocol
from uuid import UUID

from docpipe.domain.base import Frozen
from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
    LlmUsage,
)
from docpipe.domain.enums import ContextScope


class Splitter(Protocol):
    def split(self, text: str) -> list[DocumentPart]: ...


class Extractor(Protocol):
    def extract(self, part: DocumentPart) -> list[ExtractedEntity]: ...


class Classifier(Protocol):
    def classify(self, request: ClassificationRequest) -> ClassificationResponse: ...


class ContextBuilder(Protocol):
    def build(
        self, source_text: str, char_start: int, char_end: int, scope: ContextScope
    ) -> str: ...


class RequestFiles(Protocol):
    """Where a copy of each request body is kept until its run is processed."""

    def write(self, request_id: UUID, body: Mapping[str, object]) -> str: ...
    def read(self, name: str) -> bytes: ...
    def pending(self) -> list[str]: ...
    def delete(self, name: str) -> None: ...
    def reject(self, name: str) -> None: ...


class Clock(Protocol):
    def now(self) -> datetime: ...


class Sleeper(Protocol):
    def sleep(self, seconds: float) -> None: ...


class StructuredAnswer(Frozen):
    """A JSON object an LLM returned for a given schema, and what the call used."""

    data: dict[str, object]
    usage: LlmUsage


class StructuredLlm(Protocol):
    """One question to an LLM whose answer must match a JSON schema.

    Raises the same typed errors as a Classifier.
    """

    def ask(
        self, model: str, system: str, user: str, schema: dict[str, object]
    ) -> StructuredAnswer: ...
