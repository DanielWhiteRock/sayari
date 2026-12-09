"""Database engine construction."""

from sqlalchemy import Engine, create_engine

from docpipe.infrastructure.settings import Settings


def create_engine_from(settings: Settings) -> Engine:
    """Engine that survives a restarted database and keeps row values out of error messages."""
    return create_engine(settings.database_url, pool_pre_ping=True, hide_parameters=True)
