"""Command: migrate the database, then load the JSON seeds."""

from docpipe.infrastructure.db.engine import create_engine_from
from docpipe.infrastructure.db.migrate import upgrade
from docpipe.infrastructure.db.uow import SqlUnitOfWork
from docpipe.infrastructure.seeds.loader import SeedReport, load_seeds
from docpipe.infrastructure.settings import Settings


def run(settings: Settings) -> SeedReport:
    upgrade(settings.database_url)
    return load_seeds(SqlUnitOfWork(create_engine_from(settings)), settings.seeds_dir)


def main() -> None:
    report = run(Settings())
    print(report.model_dump_json())


if __name__ == "__main__":
    main()
