"""One error shape for every failure: {"error": {"code", "message"}}."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DataError, InterfaceError, OperationalError
from starlette.exceptions import HTTPException

from docpipe.domain.errors import DocumentNotFound, InvalidConfig, RequestNotSaved, TokenNotFound
from docpipe.infrastructure.logging import error_fields, get_logger

RETRY_AFTER_SECONDS = "5"
HTTP_CODES = {
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
    503: "service_unavailable",
}


def error_response(
    status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {"error": {"code": code, "message": message}}
    return JSONResponse(body, status_code=status, headers=headers)


def describe(error: RequestValidationError) -> str:
    """Where the input is wrong and why, without repeating the input itself."""
    problems = [
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()
    ]
    return "; ".join(problems)


async def on_validation(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)
    return error_response(422, "validation_error", describe(error))


async def on_not_found(_: Request, error: Exception) -> JSONResponse:
    return error_response(404, "not_found", str(error))


async def on_invalid_config(_: Request, error: Exception) -> JSONResponse:
    return error_response(422, "validation_error", str(error))


async def on_http(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, HTTPException)
    code = HTTP_CODES.get(error.status_code, "http_error")
    return error_response(error.status_code, code, str(error.detail))


async def on_request_not_saved(_: Request, error: Exception) -> JSONResponse:
    return error_response(
        503,
        "request_not_saved",
        "the request could not be saved; nothing was accepted, try again",
        headers={"Retry-After": RETRY_AFTER_SECONDS},
    )


async def on_database_down(_: Request, error: Exception) -> JSONResponse:
    get_logger().critical("database unavailable", **error_fields(error))
    return error_response(
        503,
        "service_unavailable",
        "The database is not reachable. Try again shortly.",
        {"Retry-After": RETRY_AFTER_SECONDS},
    )


async def on_unstorable(_: Request, error: Exception) -> JSONResponse:
    """A value the database or the encoder cannot hold: a NUL character, a lone surrogate,
    a number beyond 64 bits. It is the caller's input that is wrong, not the service."""
    get_logger().warning("unstorable input", **error_fields(error))
    message = "The request holds a value that cannot be stored (bad character or number)."
    return error_response(422, "validation_error", message)


async def on_unexpected(_: Request, error: Exception) -> JSONResponse:
    get_logger().error("unhandled error", **error_fields(error))
    return error_response(500, "internal_error", "Unexpected error.")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, on_validation)
    app.add_exception_handler(DocumentNotFound, on_not_found)
    app.add_exception_handler(TokenNotFound, on_not_found)
    app.add_exception_handler(InvalidConfig, on_invalid_config)
    app.add_exception_handler(RequestNotSaved, on_request_not_saved)
    app.add_exception_handler(HTTPException, on_http)
    app.add_exception_handler(OperationalError, on_database_down)
    app.add_exception_handler(InterfaceError, on_database_down)
    for unstorable in (DataError, UnicodeEncodeError, OverflowError):
        app.add_exception_handler(unstorable, on_unstorable)
    app.add_exception_handler(Exception, on_unexpected)
