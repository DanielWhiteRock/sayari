"""String enums shared by the database, the API and the domain."""

from enum import StrEnum


class Stage(StrEnum):
    EXTRACTION = "extraction"
    CLASSIFICATION = "classification"


class RunStatus(StrEnum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    CLASSIFYING = "classifying"
    COMPLETED = "completed"
    FAILED = "failed"
    SUPERSEDED = "superseded"


class RequestSource(StrEnum):
    """Where a stored request came from: the HTTP API, or a file replayed on startup."""

    API = "api"
    REPLAY = "replay"


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TokenStatus(StrEnum):
    PENDING = "pending"
    CLASSIFIED = "classified"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class NlpConfidence(StrEnum):
    HIGH = "high"
    LOW = "low"
    REVIEW = "review"


class Category(StrEnum):
    PERSON = "PERSON"
    COMPANY = "COMPANY"
    ADDRESS = "ADDRESS"
    DATE = "DATE"
    NORP = "NORP"
    FAC = "FAC"
    GPE = "GPE"
    LOC = "LOC"
    PRODUCT = "PRODUCT"
    EVENT = "EVENT"
    WORK_OF_ART = "WORK_OF_ART"
    LAW = "LAW"
    LANGUAGE = "LANGUAGE"
    TIME = "TIME"
    PERCENT = "PERCENT"
    MONEY = "MONEY"
    QUANTITY = "QUANTITY"
    ORDINAL = "ORDINAL"
    CARDINAL = "CARDINAL"
    UNKNOWN = "UNKNOWN"
    NOT_ENTITY = "NOT_ENTITY"  # the classifier decided the candidate is not an entity


class ContextScope(StrEnum):
    NONE = "none"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SECTION = "section"


class ConfigStatus(StrEnum):
    DRAFT = "draft"
    ACTIVE = "active"
    RETIRED = "retired"


class PromptKind(StrEnum):
    CLASSIFICATION = "classification"
    JUDGE = "judge"


class LlmOutcome(StrEnum):
    OK = "ok"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    INVALID_OUTPUT = "invalid_output"
    REFUSED = "refused"
    ERROR = "error"
