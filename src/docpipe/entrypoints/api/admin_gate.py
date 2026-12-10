"""The admin token is checked before anything of an /admin request is read.

A route dependency alone runs after the body has been parsed, so a caller without the
token could still learn how the body is validated. The gate answers first.
"""

import hmac
import json

from starlette.types import ASGIApp, Receive, Scope, Send

DISABLED = (503, "service_unavailable", "The admin API is disabled: ADMIN_API_TOKEN is not set.")
REFUSED = (401, "unauthorized", "A valid X-Admin-Token header is required.")
Denial = tuple[int, str, str]


def admin_denial(configured: str, sent: str | None) -> Denial | None:
    """Why the caller may not use the admin API, or None when the token matches."""
    if not configured:
        return DISABLED
    if not hmac.compare_digest((sent or "").encode(), configured.encode()):
        return REFUSED
    return None


class AdminGateMiddleware:
    def __init__(self, app: ASGIApp, token: str, prefix: str = "/admin") -> None:
        self._app = app
        self._token = token
        self._prefix = prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "") if scope["type"] == "http" else ""
        if path != self._prefix and not path.startswith(self._prefix + "/"):
            await self._app(scope, receive, send)
            return
        sent = dict(scope["headers"]).get(b"x-admin-token")
        denial = admin_denial(self._token, sent.decode("latin-1") if sent is not None else None)
        if denial is None:
            await self._app(scope, receive, send)
            return
        status, code, message = denial
        body = json.dumps({"error": {"code": code, "message": message}}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", b"%d" % len(body))]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
