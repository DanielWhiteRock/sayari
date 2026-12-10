"""The HTTP application.

uvicorn --factory docpipe.entrypoints.api.app:create_app_from_env --port 8080
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.exc import InterfaceError, OperationalError

from docpipe.application.request_replay import ReplayBody, ReplayRequests
from docpipe.entrypoints.api import (
    routes_admin,
    routes_documents,
    routes_ops,
    routes_request_files,
    routes_tokens,
    routes_ui,
)
from docpipe.entrypoints.api.admin_gate import AdminGateMiddleware
from docpipe.entrypoints.api.body_limit import BodyLimitMiddleware
from docpipe.entrypoints.api.errors import install_error_handlers
from docpipe.entrypoints.api.schemas import ProcessRequest
from docpipe.infrastructure.db.engine import create_engine_from
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.logging import configure_logging, error_fields
from docpipe.infrastructure.request_files import RequestFileStore
from docpipe.infrastructure.settings import Settings
from docpipe.infrastructure.system import SystemClock

log = logging.getLogger(__name__)
# Errors that say nothing about the file: stop replaying, keep every file for the next start.
OUTAGES = (OperationalError, InterfaceError, OSError)


def parse_request(raw: bytes) -> ReplayBody:
    """A stored request, checked by the same rules as a request on the wire."""
    body = ProcessRequest.model_validate_json(raw)
    return ReplayBody(document_id=body.document_id, text=body.text, force=body.force)


@asynccontextmanager
async def replay_on_startup(app: FastAPI) -> AsyncIterator[None]:
    """Before serving, submit the request files that never reached the database.

    With the database down the API still starts; the files wait for the next start.
    """
    replay = ReplayRequests(
        app.state.uow, app.state.request_files, SystemClock(), parse_request, OUTAGES
    )
    try:
        replay.execute()
    except OUTAGES as error:
        log.critical("request replay failed", extra=error_fields(error))
    yield


def create_app(settings: Settings) -> FastAPI:
    """Build the app. No connection is opened until the first request needs one."""
    app = FastAPI(title="Document processing pipeline", version="0.1.0", lifespan=replay_on_startup)
    app.state.settings = settings
    app.state.uow = SqlUnitOfWork(create_engine_from(settings))
    app.state.request_files = RequestFileStore(settings.requests_dir)
    token = settings.admin_api_token.get_secret_value() if settings.admin_api_token else ""
    app.add_middleware(AdminGateMiddleware, token=token)
    # Added last, so it runs first: the size limit covers every route, the admin ones too.
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)
    install_error_handlers(app)
    app.include_router(routes_documents.router)
    app.include_router(routes_tokens.router)
    app.include_router(routes_admin.router)
    app.include_router(routes_request_files.router)
    app.include_router(routes_ops.router)
    app.include_router(routes_ui.router)
    return app


def create_app_from_env() -> FastAPI:
    settings = Settings()
    configure_logging("api", settings.log_dir)
    return create_app(settings)
