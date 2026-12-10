"""The body size limit, driven through a tiny application with no database behind it."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import pytest
from httpx2 import Response
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from docpipe.entrypoints.api.body_limit import BodyLimitMiddleware

LIMIT = 100


class Recorder:
    """Remembers how many body bytes the wrapped application actually saw."""

    def __init__(self) -> None:
        self.received: list[int] = []
        self.completed = 0

    async def echo(self, request: Request) -> JSONResponse:
        seen = 0
        try:
            async for chunk in request.stream():
                seen += len(chunk)
                self.received.append(seen)
        except ClientDisconnect:
            return JSONResponse({"bytes": seen, "note": "reply to a client that went away"})
        self.completed += 1
        return JSONResponse({"bytes": seen})

    async def ignore_body(self, _: Request) -> PlainTextResponse:
        self.completed += 1
        return PlainTextResponse("did not read the body")


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def client(recorder: Recorder) -> Iterator[TestClient]:
    routes = [
        Route("/echo", recorder.echo, methods=["POST", "PUT", "GET"]),
        Route("/ignore", recorder.ignore_body, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    app.add_middleware(BodyLimitMiddleware, max_bytes=LIMIT)
    with TestClient(app) as test_client:
        yield test_client


def chunks(*sizes: int) -> Iterator[bytes]:
    for size in sizes:
        yield b"x" * size


def assert_too_large(response: Response) -> None:
    assert response.status_code == 413
    assert response.headers["content-type"] == "application/json"
    assert int(response.headers["content-length"]) == len(response.content)
    assert response.json() == {
        "error": {
            "code": "payload_too_large",
            "message": f"The request body is larger than {LIMIT} bytes.",
        }
    }


@pytest.mark.parametrize("size", [0, 1, LIMIT - 1, LIMIT])
def test_a_body_up_to_and_including_the_limit_passes_through_whole(
    client: TestClient, size: int
) -> None:
    response = client.post("/echo", content=b"x" * size)
    assert response.status_code == 200 and response.json() == {"bytes": size}


@pytest.mark.parametrize("size", [LIMIT + 1, LIMIT * 2, LIMIT * 1000])
def test_a_declared_length_over_the_limit_is_refused_before_the_application_runs(
    client: TestClient, recorder: Recorder, size: int
) -> None:
    assert_too_large(client.post("/echo", content=b"x" * size))
    assert recorder.received == [] and recorder.completed == 0


@pytest.mark.parametrize("sizes", [(LIMIT + 1,), (60, 60), (LIMIT, 1), (1,) * (LIMIT + 1)])
def test_a_streamed_body_is_cut_off_once_it_passes_the_limit(
    client: TestClient, recorder: Recorder, sizes: tuple[int, ...]
) -> None:
    assert_too_large(client.post("/echo", content=chunks(*sizes)))
    assert all(seen <= LIMIT for seen in recorder.received), "the application saw too much"
    assert recorder.completed == 0, "the application was told the client went away"


def test_a_streamed_body_at_exactly_the_limit_is_accepted(client: TestClient) -> None:
    response = client.post("/echo", content=chunks(40, 40, 20))
    assert response.status_code == 200 and response.json() == {"bytes": LIMIT}


def test_the_limit_counts_bytes_not_characters(client: TestClient) -> None:
    text = "\u00e9" * (LIMIT // 2 + 1)
    assert len(text) < LIMIT < len(text.encode())
    assert_too_large(client.post("/echo", content=text.encode()))
    fits = "\u00e9" * (LIMIT // 2)
    assert client.post("/echo", content=fits.encode()).json() == {"bytes": LIMIT}


def test_an_oversized_stream_gets_413_even_if_the_application_never_reads_it(
    client: TestClient,
) -> None:
    small = client.post("/ignore", content=chunks(10))
    assert small.status_code == 200 and small.text == "did not read the body"
    declared = client.post("/ignore", content=b"x" * (LIMIT + 1))
    assert_too_large(declared)


def test_the_limit_applies_to_every_method_that_carries_a_body(client: TestClient) -> None:
    assert_too_large(client.put("/echo", content=b"x" * (LIMIT + 1)))
    assert_too_large(client.request("GET", "/echo", content=b"x" * (LIMIT + 1)))


def test_requests_without_a_body_are_untouched(client: TestClient) -> None:
    response = client.get("/echo")
    assert response.status_code == 200 and response.json() == {"bytes": 0}


def test_one_refused_request_does_not_affect_the_next(client: TestClient) -> None:
    assert_too_large(client.post("/echo", content=chunks(LIMIT, LIMIT)))
    after = client.post("/echo", content=b"x" * 10)
    assert after.status_code == 200 and after.json() == {"bytes": 10}


def test_the_application_starts_and_stops_through_the_middleware(recorder: Recorder) -> None:
    events: list[str] = []

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        events.append("up")
        yield
        events.append("down")

    app = Starlette(routes=[Route("/echo", recorder.echo, methods=["POST"])], lifespan=lifespan)
    app.add_middleware(BodyLimitMiddleware, max_bytes=LIMIT)
    with TestClient(app) as test_client:
        assert events == ["up"]
        assert test_client.post("/echo", content=b"abc").json() == {"bytes": 3}
    assert events == ["up", "down"]
