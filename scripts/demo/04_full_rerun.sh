#!/usr/bin/env bash
# Scenario 4: full rerun. Force reprocessing; the old run's tokens are replaced.
source "$(dirname "$0")/lib.sh"
DOC="rerun-$RUN_ID"

say "4. Full rerun: process the medium document, then POST it again with force=true"
first="$(post_document "$DOC" "$DOCS/medium.txt")"; echo "$first"
wait_for_status "$DOC" completed
run1="$(echo "$first" | field run_id)"
old_token="$(curl -sS "$API/documents/$DOC/tokens?limit=1" | field id)"
total1="$(status "$DOC" | field total_tokens)"

same="$(post_document "$DOC" "$DOCS/medium.txt")"
[ "$(echo "$same" | field run_id)" = "$run1" ] || fail "same text without force must return the same run"
echo "  same text, no force -> same run ($run1), nothing reprocessed"

second="$(post_document "$DOC" "$DOCS/medium.txt" true)"; echo "$second"
run2="$(echo "$second" | field run_id)"
[ "$(echo "$second" | field run_number)" = "2" ] || fail "expected run_number 2"
[ "$run2" != "$run1" ] || fail "force must start a new run"
wait_for_status "$DOC" completed
total2="$(status "$DOC" | field total_tokens)"
gone="$(curl -sS -o /dev/null -w '%{http_code}' "$API/tokens/$old_token/trace")"
[ "$gone" = "404" ] || fail "a token of the old run still exists (HTTP $gone)"
[ "$total1" = "$total2" ] || fail "token count changed from $total1 to $total2"
pass "run 2 replaced run 1: old tokens are gone, $total2 new tokens classified"
