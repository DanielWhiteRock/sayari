# Shared helpers for the demo scripts. Needs only curl and docker compose.
set -euo pipefail

API="${API:-http://localhost:8080}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DOCS="$ROOT/data/documents"
RUN_ID="${RUN_ID:-$(date +%s)}"

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass() { printf '\033[32mPASS\033[0m %s\n' "$*"; }
fail() { printf '\033[31mFAIL\033[0m %s\n' "$*" >&2; exit 1; }

# post_document <document_id> <file> [force]  -> prints the response JSON
post_document() {
  local id="$1" file="$2" force="${3:-false}"
  docker compose exec -T api python -c '
import json, sys
print(json.dumps({"document_id": sys.argv[1], "text": sys.stdin.read(), "force": sys.argv[2] == "true"}))
' "$id" "$force" < "$file" |
    curl -sS -X POST "$API/process" -H 'Content-Type: application/json' --data-binary @-
}

status() { curl -sS "$API/documents/$1/status"; }

# field <name>  -> first value of a top-level number or string field read from stdin
# (the nested stage objects are removed first, so "status" means the run's status)
field() {
  sed -e 's/"extraction":{[^}]*}//' -e 's/"classification":{[^}]*}//' |
    sed -n "s/.*\"$1\":[[:space:]]*\"\{0,1\}\([^,\"}]*\)\"\{0,1\}.*/\1/p" | head -n 1
}

# stage_field <stage> <name> -> a field inside the "extraction" or "classification" object
stage_field() {
  sed -n "s/.*\"$1\":{\([^}]*\)}.*/\1/p" | sed -n "s/.*\"$2\":[[:space:]]*\"\{0,1\}\([^,\"}]*\)\"\{0,1\}.*/\1/p"
}

# wait_for_status <document_id> <wanted> [seconds]
wait_for_status() {
  local id="$1" wanted="$2" limit="${3:-300}" now=""
  for _ in $(seq 1 "$((limit * 2))"); do
    now="$(status "$id" | field status)"
    [ "$now" = "$wanted" ] && return 0
    [ "$now" = "failed" ] && fail "$id failed: $(status "$id")"
    sleep 0.5
  done
  fail "$id did not reach '$wanted' within ${limit}s (last: $now)"
}

count_tokens() { curl -sS "$API/documents/$1/tokens?limit=1${2:+&$2}" | field total; }
