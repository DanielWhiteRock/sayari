"""Ports: what the application needs from the outside world."""

from datetime import datetime
from typing import Protocol

from docpipe.domain.entities import (
    ClassificationRequest,
    ClassificationResponse,
    DocumentPart,
    ExtractedEntity,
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


class Clock(Protocol):
    def now(self) -> datetime: ...


class Sleeper(Protocol):
    def sleep(self, seconds: float) -> None: ...
