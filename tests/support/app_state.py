"""Shared state and helpers of the in-memory unit of work (app_extra, app_config)."""

from dataclasses import dataclass, field
from uuid import UUID

from docpipe.domain import config_models as cm
from docpipe.domain import enums as en
from docpipe.domain import records as rec
from docpipe.domain.base import Frozen

ACTIVE, DRAFT, RETIRED = en.ConfigStatus.ACTIVE, en.ConfigStatus.DRAFT, en.ConfigStatus.RETIRED
JOB, RUN, PENDING = en.JobStatus, en.RunStatus, en.TokenStatus.PENDING
REQUEUED = dict.fromkeys(("lease_owner", "lease_expires_at", "ended_at", "last_error"))


@dataclass
class State:
    documents: dict[str, rec.DocumentRecord] = field(default_factory=dict)
    runs: dict[UUID, rec.RunRecord] = field(default_factory=dict)
    texts: dict[UUID, str] = field(default_factory=dict)
    jobs: dict[UUID, rec.JobRecord] = field(default_factory=dict)
    tokens: dict[UUID, rec.TokenRecord] = field(default_factory=dict)
    calls: dict[UUID, rec.LlmCallWithTrace] = field(default_factory=dict)
    prompts: dict[UUID, cm.PromptVersion] = field(default_factory=dict)
    rulesets: dict[int, cm.Ruleset] = field(default_factory=dict)
    ruleset_status: dict[int, en.ConfigStatus] = field(default_factory=dict)
    ladders: dict[int, cm.Ladder] = field(default_factory=dict)
    ladder_status: dict[int, en.ConfigStatus] = field(default_factory=dict)
    golden: dict[UUID, cm.GoldenCase] = field(default_factory=dict)
    requests: dict[UUID, rec.RequestRecord] = field(default_factory=dict)


def put[K, V: Frozen](table: dict[K, V], key: K, **changes: object) -> V:
    table[key] = table[key].model_copy(update=changes)
    return table[key]


class Repository:
    def __init__(self, state: State) -> None:
        self._s = state
