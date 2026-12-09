"""The browser UI: three static files, served with a strict content security policy.

The UI only calls this API. It has no inline script or style, so the policy can
forbid both; document text is put on the page as text nodes, never as markup.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse, Response

STATIC = Path(__file__).parent / "static"
FILES = {
    "": ("index.html", "text/html; charset=utf-8"),
    "index.html": ("index.html", "text/html; charset=utf-8"),
    "app.js": ("app.js", "text/javascript; charset=utf-8"),
    "app.css": ("app.css", "text/css; charset=utf-8"),
}
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}

router = APIRouter(include_in_schema=False)


@router.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/ui/")


@router.get("/ui/{name:path}")
def ui_file(name: str) -> Response:
    """Serve one of the known files. Anything else, including any path trick, is a 404."""
    known = FILES.get(name)
    if known is None:
        raise HTTPException(status_code=404, detail="no such page")
    filename, media_type = known
    return Response((STATIC / filename).read_bytes(), media_type=media_type, headers=HEADERS)
