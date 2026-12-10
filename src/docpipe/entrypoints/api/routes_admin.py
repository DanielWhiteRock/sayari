"""Admin API: create drafts of the configuration and maintain the golden set.

Every route needs the X-Admin-Token header. Drafts take effect only when an
evaluation activates them.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import ValidationError

from docpipe.application.config_drafts import (
    ConfigView,
    CreateLadderDraft,
    CreatePromptDraft,
    CreateRulesetDraft,
    GetActiveConfig,
    UpsertGoldenCases,
)
from docpipe.domain.config_models import NewTier, RulesetChanges
from docpipe.domain.enums import ConfigStatus
from docpipe.domain.errors import InvalidConfig
from docpipe.domain.evaluation import EvalReport
from docpipe.entrypoints.api.admin_gate import admin_denial
from docpipe.entrypoints.api.deps import Uow
from docpipe.entrypoints.api.schemas_admin import (
    EvaluationBody,
    GoldenBody,
    GoldenResult,
    LadderBody,
    LadderDraft,
    PromptBody,
    PromptDraft,
    RulesetBody,
    RulesetDraft,
)
from docpipe.entrypoints.wiring_eval import build_evaluation
from docpipe.infrastructure.nlp.pattern_validation import validate_patterns
from docpipe.infrastructure.settings import Settings


def require_admin(request: Request, x_admin_token: Annotated[str | None, Header()] = None) -> None:
    """503 when no admin token is configured, 401 unless the header matches it."""
    settings: Settings = request.app.state.settings
    configured = settings.admin_api_token.get_secret_value() if settings.admin_api_token else ""
    denial = admin_denial(configured, x_admin_token)
    if denial is not None:
        raise HTTPException(denial[0], denial[2])


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


@router.get("/config")
def active_config(uow: Uow) -> ConfigView:
    return GetActiveConfig(uow).execute()


@router.post("/prompts", status_code=201)
def create_prompt(body: PromptBody, uow: Uow) -> PromptDraft:
    prompt = CreatePromptDraft(uow).execute(body.name, body.kind, body.template)
    return PromptDraft.model_validate(prompt.model_dump())


@router.post("/entity-ruler-patterns", status_code=201)
def create_ruleset(body: RulesetBody, uow: Uow) -> RulesetDraft:
    try:
        changes = RulesetChanges(
            add=[item.to_domain() for item in body.add], remove_ids=body.remove_ids
        )
    except ValidationError as error:
        raise InvalidConfig("; ".join(item["msg"] for item in error.errors())) from None
    ruleset = CreateRulesetDraft(uow, validate_patterns).execute(changes)
    return RulesetDraft(
        version=ruleset.version, status=ConfigStatus.DRAFT, pattern_count=len(ruleset.patterns)
    )


@router.post("/escalation-tiers", status_code=201)
def create_ladder(body: LadderBody, uow: Uow) -> LadderDraft:
    tiers = [NewTier(**tier.model_dump()) for tier in body.tiers]
    ladder = CreateLadderDraft(uow).execute(tiers)
    return LadderDraft(
        version=ladder.version, status=ConfigStatus.DRAFT, tier_count=len(ladder.tiers)
    )


@router.post("/golden-set")
def upsert_golden(body: GoldenBody, uow: Uow) -> GoldenResult:
    return GoldenResult(upserted=UpsertGoldenCases(uow).execute(body.cases))


@router.post("/evaluations")
def evaluate(body: EvaluationBody, request: Request, uow: Uow) -> EvalReport:
    """Score a version against the golden set; activate it if asked and it passes.

    Runs in the request: with a real model this takes as long as the golden set needs.
    """
    settings: Settings = request.app.state.settings
    return build_evaluation(settings, uow).execute(body.kind, body.version, body.activate)
