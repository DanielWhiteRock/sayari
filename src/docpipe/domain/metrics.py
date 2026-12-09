"""Operational metrics: what an operator watches to know the pipeline is healthy."""

from docpipe.domain.base import Frozen


class StageMetrics(Frozen):
    pending_jobs: int
    oldest_pending_seconds: float | None  # how long the oldest waiting job has waited
    running_jobs: int
    failed_jobs: int
    retried_jobs: int  # jobs that needed more than one attempt
    avg_duration_seconds: float | None  # over succeeded jobs
    avg_queue_wait_seconds: float | None  # from creation to first start


class TokenMetrics(Frozen):
    """Tokens of current runs. Keys are the status, the tier number and the NLP band."""

    by_status: dict[str, int]
    by_tier: dict[str, int]
    by_band: dict[str, int]


class ModelMetrics(Frozen):
    calls: int
    by_outcome: dict[str, int]
    p50_latency_ms: float
    p95_latency_ms: float
    input_tokens: int
    output_tokens: int


class OpsMetrics(Frozen):
    stages: dict[str, StageMetrics]
    tokens: TokenMetrics
    llm: dict[str, ModelMetrics]
