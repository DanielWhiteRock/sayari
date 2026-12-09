#!/usr/bin/env bash
# Run the six demo scenarios against a running stack (docker compose up -d --build).
#
# For scenario 3 the classification has to take a few seconds. With a real LLM it does.
# With the stub, start the stack with a delay:
#   LLM_PROVIDER=stub STUB_DELAY_MS=400 docker compose up -d --build
set -euo pipefail
cd "$(dirname "$0")"
export RUN_ID="${RUN_ID:-$(date +%s)}"

curl -fsS "${API:-http://localhost:8080}/health" > /dev/null \
  || { echo "The API is not reachable. Start it with: docker compose up -d --build" >&2; exit 1; }

for script in 01_happy_path.sh 02_progress.sh 03_partial_rerun.sh 04_full_rerun.sh 05_concurrent.sh 06_query_tokens.sh; do
  bash "./$script"
done
printf '\n\033[32mAll six scenarios passed.\033[0m\n'
