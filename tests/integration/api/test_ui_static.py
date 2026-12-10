"""The browser UI: a fixed set of files, a policy that forbids inline code, and nothing else."""

import re

import pytest
from fastapi.testclient import TestClient

from docpipe.entrypoints.api.app import create_app
from tests.integration.api.conftest import make_settings
from tests.support.api_extra import error_of

DEAD_URL = "postgresql+psycopg://nobody:secret-pw@127.0.0.1:1/none?connect_timeout=1"
FILES = {
    "/ui/": "text/html; charset=utf-8",
    "/ui/index.html": "text/html; charset=utf-8",
    "/ui/app.js": "text/javascript; charset=utf-8",
    "/ui/app.css": "text/css; charset=utf-8",
}


def policy_of(headers: dict[str, str]) -> dict[str, list[str]]:
    directives = [part.split() for part in headers["content-security-policy"].split(";")]
    return {parts[0]: parts[1:] for parts in directives if parts}


@pytest.mark.parametrize(("path", "content_type"), FILES.items())
def test_each_ui_file_is_served_with_its_type_and_every_security_header(
    client: TestClient, path: str, content_type: str
) -> None:
    response = client.get(path)
    assert response.status_code == 200 and response.content
    assert response.headers["content-type"] == content_type
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-cache"
    assert "content-security-policy" in response.headers


def test_the_policy_allows_only_same_origin_code_and_forbids_framing(client: TestClient) -> None:
    policy = policy_of(dict(client.get("/ui/").headers))
    assert policy["default-src"] == ["'self'"]
    assert policy["script-src"] == ["'self'"]
    assert policy["style-src"] == ["'self'"]
    assert policy["object-src"] == ["'none'"]
    assert policy["base-uri"] == ["'none'"]
    assert policy["frame-ancestors"] == ["'none'"]
    assert policy["form-action"] == ["'self'"]
    sources = [source for values in policy.values() for source in values]
    for loose in ("'unsafe-inline'", "'unsafe-eval'", "*", "http:", "https:", "blob:"):
        assert loose not in sources
    assert "data:" not in policy["script-src"] + policy["style-src"] + policy["default-src"]


def test_the_index_and_its_trailing_slash_form_are_the_same_page(client: TestClient) -> None:
    assert client.get("/ui/").content == client.get("/ui/index.html").content
    for path in ("/", "/ui"):
        redirect = client.get(path, follow_redirects=False)
        assert redirect.status_code in (302, 307, 308), path
        assert redirect.headers["location"].endswith("/ui/")
    assert "Document pipeline" in client.get("/", follow_redirects=True).text


def test_everything_the_page_loads_is_one_of_the_served_files(client: TestClient) -> None:
    page = client.get("/ui/").text
    references = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", page)
    assert sorted(references) == ["/ui/app.css", "/ui/app.js"]
    for reference in references:
        assert client.get(reference).status_code == 200
    stylesheet = client.get("/ui/app.css").text
    assert "@import" not in stylesheet and "url(" not in stylesheet


def test_the_page_has_nothing_the_policy_would_block(client: TestClient) -> None:
    page = client.get("/ui/").text
    assert re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", page) == [], "inline script"
    assert re.findall(r"<style\b", page) == [], "inline stylesheet"
    assert re.findall(r"\sstyle\s*=", page) == [], "inline style attribute"
    assert re.findall(r"\son[a-z]+\s*=", page) == [], "inline event handler"
    assert re.findall(r"javascript:", page, flags=re.IGNORECASE) == []
    assert re.findall(r"""["'](?:https?:)?//""", page) == [], "resource from another origin"


def test_the_script_never_turns_text_into_markup_or_code(client: TestClient) -> None:
    script = client.get("/ui/app.js").text
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                 "new Function", "DOMParser", "srcdoc", "setTimeout('"):  # fmt: skip
        assert sink not in script, sink
    assert "textContent" in script
    assert re.findall(r"""["'`](?:https?:)?//[a-z]""", script) == [], "the UI calls only this API"


def test_the_script_holds_no_admin_route_or_token(client: TestClient) -> None:
    script = client.get("/ui/app.js").text.lower()
    assert "/admin" not in script and "x-admin-token" not in script


@pytest.mark.parametrize(
    "path",
    [
        "/ui/../app.py",
        "/ui/%2e%2e/app.py",
        "/ui/%2e%2e%2fapp.py",
        "/ui/..%2f..%2f..%2f..%2fetc%2fpasswd",
        "/ui/..%5c..%5capp.py",
        "/ui/....//....//app.py",
        "/ui//etc/passwd",
        "/ui/%2Fetc%2Fpasswd",
        "/ui/static/app.js",
        "/ui/./app.js/",
        "/ui/app.js/",
        "/ui/app.js%00",
        "/ui/app.js%00.css",
        "/ui/%00",
        "/ui/APP.JS",
        "/ui/Index.html",
        "/ui/app.js.map",
        "/ui/app.py",
        "/ui/routes_ui.py",
        "/ui/__init__.py",
        "/ui/.env",
        "/ui/index.html/app.js",
        "/ui/" + "a" * 10_000,
        "/ui/%F0%9F%8E%89",
    ],
)
def test_any_path_but_the_known_files_is_404_with_no_file_content(
    client: TestClient, path: str
) -> None:
    response = client.get(path)
    assert response.status_code == 404, response.text[:200]
    error = error_of(response)
    assert error["code"] == "not_found" and error["message"] in ("no such page", "Not Found")
    assert "import" not in response.text and "root:" not in response.text


def test_a_query_string_does_not_change_which_file_is_served(client: TestClient) -> None:
    plain = client.get("/ui/app.js")
    for query in ("?v=2", "?file=../app.py", "?name=app.css", "?<script>"):
        response = client.get(f"/ui/app.js{query}")
        assert response.status_code == 200 and response.content == plain.content
        assert response.headers["content-type"] == plain.headers["content-type"]


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
def test_the_ui_is_read_only(client: TestClient, method: str) -> None:
    before = client.get("/ui/app.js").content
    response = client.request(method, "/ui/app.js", content=b"alert(1)")
    assert response.status_code == 405
    assert error_of(response)["code"] == "method_not_allowed"
    assert client.get("/ui/app.js").content == before


def test_the_ui_files_are_served_even_when_the_database_is_down() -> None:
    with TestClient(create_app(make_settings(DEAD_URL)), raise_server_exceptions=False) as client:
        for path, content_type in FILES.items():
            response = client.get(path)
            assert response.status_code == 200 and response.headers["content-type"] == content_type
        assert client.get("/health").status_code == 503
