"""Database engine construction."""

from sqlalchemy import Engine, create_engine

from docpipe.infrastructure.settings import Settings


def create_engine_from(settings: Settings) -> Engine:
    """Engine with connection health checks, so a restarted database is survived."""
    return create_engine(settings.database_url, pool_pre_ping=True)
