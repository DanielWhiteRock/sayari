"""What routes need, taken from the application state set up in create_app."""

from typing import Annotated

from fastapi import Depends, Request

from docpipe.infrastructure.db.uow import SqlUnitOfWork


def get_uow(request: Request) -> SqlUnitOfWork:
    uow: SqlUnitOfWork = request.app.state.uow
    return uow


Uow = Annotated[SqlUnitOfWork, Depends(get_uow)]
