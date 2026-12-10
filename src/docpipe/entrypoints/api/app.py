"""The HTTP application.

uvicorn --factory docpipe.entrypoints.api.app:create_app_from_env --port 8080
"""

from fastapi import FastAPI

from docpipe.entrypoints.api import (
    routes_admin,
    routes_documents,
    routes_ops,
    routes_tokens,
    routes_ui,
)
from docpipe.entrypoints.api.admin_gate import AdminGateMiddleware
from docpipe.entrypoints.api.body_limit import BodyLimitMiddleware
from docpipe.entrypoints.api.errors import install_error_handlers
from docpipe.infrastructure.db.engine import create_engine_from
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.logging import configure_logging
from docpipe.infrastructure.request_files import RequestFileStore
from docpipe.infrastructure.settings import Settings


def create_app(settings: Settings) -> FastAPI:
    """Build the app. No connection is opened until the first request needs one."""
    app = FastAPI(title="Document processing pipeline", version="0.1.0")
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
    app.include_router(routes_ops.router)
    app.include_router(routes_ui.router)
    return app


def create_app_from_env() -> FastAPI:
    settings = Settings()
    configure_logging("api", settings.log_dir)
    return create_app(settings)
