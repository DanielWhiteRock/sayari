"""Admin API: delete the request copies of finished runs. Needs the X-Admin-Token header."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel

from docpipe.application.request_cleanup import DeleteRequestFiles
from docpipe.domain.enums import RunStatus
from docpipe.entrypoints.api.deps import Uow
from docpipe.entrypoints.api.routes_admin import require_admin
from docpipe.infrastructure.system import SystemClock

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])
Finished = Literal["completed", "failed", "superseded"]


class DeletedFiles(BaseModel):
    status: Finished
    deleted: int


@router.delete("/request-files")
def delete_request_files(
    request: Request, uow: Uow, status: Annotated[Finished, Query()] = "completed"
) -> DeletedFiles:
    """Delete the request files of runs with this status. A run still in progress keeps its."""
    files = request.app.state.request_files
    deleted = DeleteRequestFiles(uow, files, SystemClock()).execute(RunStatus(status))
    return DeletedFiles(status=status, deleted=deleted)
