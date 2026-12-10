"""Call every route of the running API once and check what comes back.

    uv run python scripts/check_routes.py [--api http://localhost:8080] [--admin-token TOKEN]

Uses one small document of its own (`route-check`). Without an admin token the admin
routes are only checked for refusing the call.
"""

import argparse
import sys
import time
from typing import Any

import httpx

TEXT = "Apple Inc. hired John Smith in Paris on January 5, 2024 for $2 million."


class Checker:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        self.failures = 0

    def call(self, method: str, path: str, expect: int, **kwargs: Any) -> Any:
        response = self._client.request(method, path, **kwargs)
        ok = response.status_code == expect
        self.failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {method:<5}{path:<58}{response.status_code}")
        if "json" in response.headers.get("content-type", ""):
            return response.json()
        return response.text

    def expect(self, what: str, condition: bool) -> None:
        self.failures += not condition
        print(f"{'ok  ' if condition else 'FAIL'}       {what}")


def wait_completed(check: Checker, client: httpx.Client, document: str) -> dict[str, Any]:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        status: dict[str, Any] = client.get(f"/documents/{document}/status").json()
        if status["status"] in ("completed", "failed"):
            return status
        time.sleep(1)
    check.expect("document finished within 300 s", False)
    return status


def public_routes(check: Checker, client: httpx.Client) -> None:
    doc = "route-check"
    check.call("GET", "/health", 200)
    accepted = check.call(
        "POST", "/process", 202, json={"document_id": doc, "text": TEXT, "force": True}
    )
    check.expect("POST /process answers with a run id", "run_id" in accepted)
    check.call("POST", "/process", 422, json={"document_id": "bad id!", "text": TEXT})
    check.call("POST", "/process", 422, json={"document_id": doc})
    check.call("GET", "/process", 405)
    status = wait_completed(check, client, doc)
    check.expect("run completed", status["status"] == "completed")
    check.expect(
        "processed_count equals total_tokens", status["processed_count"] == status["total_tokens"]
    )
    stages = (status["extraction"], status["classification"])
    check.expect(
        "both stages report a duration", all(s["duration_seconds"] is not None for s in stages)
    )
    check.call("GET", f"/documents/{doc}/status", 200)
    check.call("GET", "/documents/no-such-document/status", 404)
    listing = check.call("GET", "/documents", 200)
    check.expect("document is listed", any(i["document_id"] == doc for i in listing["items"]))
    text = check.call("GET", f"/documents/{doc}/text", 200)
    check.expect("text is returned unchanged", text["text"] == TEXT)
    tokens = check.call("GET", f"/documents/{doc}/tokens", 200)
    check.expect("tokens were stored", tokens["total"] >= 4)
    check.expect(
        "every offset points at the token's text",
        all(TEXT[t["char_start"] : t["char_end"]] == t["text"] for t in tokens["items"]),
    )
    people = check.call("GET", f"/documents/{doc}/tokens?classification=PERSON", 200)
    check.expect(
        "classification filter returns only that label",
        all(t["classification"] == "PERSON" for t in people["items"]),
    )
    check.call("GET", f"/documents/{doc}/tokens?classification=NOT_A_LABEL", 422)
    check.call("GET", f"/documents/{doc}/tokens?status=classified&page=1&limit=2", 200)
    check.call("GET", "/documents/no-such-document/tokens", 404)
    check.call("GET", "/tokens?classification=MONEY&limit=5", 200)
    trace = check.call("GET", f"/tokens/{tokens['items'][0]['id']}/trace", 200)
    check.expect("trace names its token", trace["token_id"] == tokens["items"][0]["id"])
    check.call("GET", "/tokens/00000000-0000-0000-0000-000000000000/trace", 404)
    check.call("GET", "/tokens/not-a-uuid/trace", 422)
    check.call("GET", "/", 307, follow_redirects=False)
    check.call("GET", "/ui/", 200)
    check.call("GET", "/ui/app.js", 200)
    check.call("GET", "/ui/app.css", 200)
    check.call("GET", "/ui/secret.txt", 404)
    check.call("GET", "/openapi.json", 200)
    metrics = check.call("GET", "/ops/metrics", 200)
    assert {"stages", "tokens", "llm"} <= set(metrics), sorted(metrics)
    check.call("GET", "/no-such-route", 404)


def admin_routes(check: Checker, token: str | None) -> None:
    check.call("GET", "/admin/config", 401)
    check.call("GET", "/admin/config", 401, headers={"X-Admin-Token": "wrong"})
    check.call("POST", "/admin/evaluations", 401, json={})
    if token is None:
        print("      (no --admin-token: authorised admin calls skipped)")
        return
    headers = {"X-Admin-Token": token}
    config = check.call("GET", "/admin/config", 200, headers=headers)
    check.expect("active config names a ruleset version", config["ruleset"]["version"] >= 1)
    for path in ("prompts", "entity-ruler-patterns", "escalation-tiers", "golden-set"):
        check.call("POST", f"/admin/{path}", 422, headers=headers, json={"nonsense": True})
    check.call("POST", "/admin/evaluations", 422, headers=headers, json={"kind": "nonsense"})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--admin-token")
    args = parser.parse_args()
    with httpx.Client(base_url=args.api, timeout=60) as client:
        check = Checker(client)
        public_routes(check, client)
        admin_routes(check, args.admin_token)
    print(f"\n{'ALL ROUTES OK' if not check.failures else f'{check.failures} FAILED'}")
    return 1 if check.failures else 0


if __name__ == "__main__":
    sys.exit(main())
