#!/usr/bin/env bash
# Scenario 1: submit a document, see it complete, see every token classified.
source "$(dirname "$0")/lib.sh"
DOC="happy-$RUN_ID"

say "1. Happy path: POST /process with the small document"
post_document "$DOC" "$DOCS/small.txt"; echo
wait_for_status "$DOC" completed
FINAL="$(status "$DOC")"; echo "$FINAL"

total="$(echo "$FINAL" | field total_tokens)"
processed="$(echo "$FINAL" | field processed_count)"
classified="$(count_tokens "$DOC" status=classified)"
[ "$total" -ge 5 ] || fail "expected at least 5 tokens, got $total"
[ "$processed" = "$total" ] || fail "processed $processed of $total"
[ "$classified" = "$total" ] || fail "only $classified of $total tokens are classified"
for stage in extraction classification; do
  seconds="$(echo "$FINAL" | stage_field "$stage" duration_seconds)"
  [ -n "$seconds" ] && [ "$seconds" != "null" ] || fail "$stage has no duration"
  echo "$stage took ${seconds}s"
done
pass "document completed, $processed/$total tokens classified, both stage durations recorded"
